# Keras Time-Series Benchmark: Transformer Classification & LSTM Forecasting

CMPE 401 — Instructor-defined Project 2

This project reproduces, organizes, and extends two official Keras time-series examples:

| | Task | Dataset | Model | Notebook |
|---|---|---|---|---|
| 1 | Classification | FordA (engine sensor) | Transformer encoder | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/river-kris/Keras-Timeseries/blob/main/notebooks/01_transformer_classification.ipynb) |
| 2 | Forecasting | Jena Climate (weather) | LSTM | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/river-kris/Keras-Timeseries/blob/main/notebooks/02_lstm_weather_forecasting.ipynb) |

> **TL;DR of findings:** The LSTM forecasting baseline reproduced: it predicts temperature 12 h ahead with about 2.46 °C validation MAE. Of three controlled changes, **stacking a second LSTM layer gave the best result (−8.0 % val MSE averaged over 3 seeds, 2.37 °C MAE)**, while doubling the hidden size made results worse (+15.6 %). Every stacked seed beat every baseline seed, so the gain is not seed noise. A naive "same hour yesterday" forecast already reaches 2.59 °C, so the LSTM's real margin over a trivial rule is small (−4.9 % MAE for the baseline, −8.7 % for the stacked model). The official Transformer classifier did **not** reproduce (51.6 % test accuracy vs. ~85 % reported). We measured why: with one input channel, every `LayerNormalization` outputs the same constant for every input, so the trained model gives all 1,320 test series the same prediction. Fixing that alone (projecting the input to 64 channels) did not help. The ~85 % comes from an older version of the example with a different pooling layer: restoring it gives **86.7 %**. **Removing the Transformer entirely gives 87.3 %, trained 61× faster**, so the official example's accuracy never came from the Transformer. Its encoder blocks only add a constant, and a plain MLP on the raw series does the classifying.

---

## Table of contents
1. [Objective](#1-objective)
2. [Datasets](#2-datasets)
3. [Models](#3-models)
4. [Repository structure](#4-repository-structure)
5. [How to run](#5-how-to-run)
6. [Baseline reproduction (Task 1)](#6-baseline-reproduction-task-1)
7. [Improvements (Task 2)](#7-improvements-task-2)
8. [Benchmark summary (Task 3)](#8-benchmark-summary-task-3)
9. [Questions (Task 4)](#9-questions-task-4)
10. [Team contributions](#10-team-contributions)
11. [References](#11-references)

---

## 1. Objective
- Understand the difference between time-series **classification** (one label per sequence) and **forecasting** (predict a future value).
- Understand the difference between a **Transformer** (self-attention over all time steps at once) and an **LSTM** (recurrent, step-by-step hidden state).
- Reproduce both official baselines, make at least three controlled changes to one of them, and summarize the results as a benchmark.

## 2. Datasets

### FordA (classification)
- **Source:** UCR Time Series Classification Archive (loaded from the `hfawaz/cd-diagram` GitHub mirror, as in the official example).
- **Sample:** one engine-noise measurement of **500 time steps** from a single sensor, so the input shape is `(500, 1)`.
- **Labels:** 2 classes (whether a certain engine symptom is present), stored as −1 / 1 and mapped to 0 / 1.
- **Splits:** 3,601 training series, of which 20 % are held out for validation (`validation_split=0.2`), and 1,320 test series. The test set is roughly balanced: 681 class 0 and 639 class 1.
- **Preprocessing:** none beyond reshaping and label mapping. The series in the archive are already z-normalized.

![FordA samples](figures/transformer_baseline_data_samples.png)

### Jena Climate 2009–2016 (forecasting)
- **Source:** weather station of the Max Planck Institute for Biogeochemistry in Jena, Germany. It has **14 features** (pressure, temperature, humidity, wind, …) recorded **every 10 minutes** from 2009 to 2016, about 420,000 rows in total.
- **Features used (7):** pressure, temperature, saturation vapor pressure, vapor pressure deficit, specific humidity, air density, and wind speed. These are the features the official example selects after looking at the correlation heatmap below.
- **Target:** temperature (°C) **72 records = 12 hours** after the end of the input window. Because the window is sampled every 6th record, its last sampled point is 6 records before the window's end, so the target is 78 records (13 h) after the most recent input value.
- **Input window:** the past 720 records (5 days), sampled every 6th record (hourly), giving 120 time steps.
- **Split:** chronological, with the first 71.5 % for training and the remaining 28.5 % for validation. There is no separate test set.
- **Normalization:** each feature is standardized with the mean and standard deviation of the **training** portion only, so no information leaks from the validation data. MAE is converted back to °C by multiplying by the training standard deviation of temperature.

![Jena feature correlation](figures/lstm_baseline_feature_correlation.png)

## 3. Models

### Transformer encoder classifier
| | |
|---|---|
| Input | `(500, 1)` univariate sequence |
| Architecture | 4 × [Multi-head attention (4 heads, head size 256) → Dropout → LayerNorm → residual → Conv1D FFN → LayerNorm → residual] → GlobalAveragePooling1D over time (`channels_last`; before January 2024 the official code used `channels_first`, see Section 6) → Dense(128) → Dropout(0.4) → Dense(2, softmax) |
| Loss / metric | Sparse categorical cross-entropy / accuracy |
| Training | Adam lr = 1e-4, batch 64, up to 150 epochs, early stopping (patience 10) |

### LSTM forecaster
| | |
|---|---|
| Input | `(120, 7)`: 120 hourly steps (past 720 records, sampled every 6) × 7 features |
| Architecture | LSTM(32) → Dense(1) |
| Output | Normalized temperature 72 records (12 h) after the input window |
| Loss / metric | MSE / MAE |
| Training | Adam lr = 1e-3, batch 256, 10 epochs, early stopping (patience 5), best-checkpoint |

### How the two models process a sequence
The **LSTM** reads the sequence one step at a time, in order. At each step it updates a hidden state (here a vector of 32 numbers), and gates decide what to keep, forget, or add. The final hidden state summarizes the whole window and goes into a single Dense layer that outputs the forecast. Information from early time steps has to survive many updates to reach the output, so time order is built into the model.

The **Transformer** encoder looks at all 500 time steps at once. Self-attention lets every step compare itself with every other step and take a weighted mix of them, so distant points interact directly. Because nothing is processed in order, the model has no built-in sense of time order (this example adds no positional encoding). Global average pooling then turns the per-step outputs into one vector for classification.

The tasks also differ. **Classification** maps a whole sequence to one label (fault / no fault), scored with cross-entropy and accuracy. **Forecasting** maps a window of the past to a future value, scored with MSE / MAE.

## 4. Repository structure
```
.
├── notebooks/
│   ├── 01_transformer_classification.ipynb   # FordA + Transformer (baseline & experiments)
│   └── 02_lstm_weather_forecasting.ipynb     # Jena Climate + LSTM (baseline & experiments)
├── results/
│   └── <run_name>/                           # one folder per training run
│       ├── config.json                       # hyperparameters used
│       ├── metrics.json                      # final metrics, epochs, params, train time
│       ├── history.csv                       # per-epoch loss/metrics
│       ├── model.weights.h5                  # trained weights
│       ├── layernorm_diagnostic.json         # Transformer runs only: LayerNorm input/output spread
│       └── *.png                             # loss/accuracy curves, predictions
├── figures/                                  # figures used in this README
├── scripts/
│   ├── collect_results.py                    # builds the benchmark tables from results/
│   └── layernorm_diagnostic.py               # LayerNorm check on a saved Transformer run
├── requirements.txt
└── README.md
```

## 5. How to run

### Google Colab (recommended)
1. Click an **Open in Colab** badge above.
2. `Runtime > Change runtime type > T4 GPU`.
3. Leave `CONFIG` at its defaults for the baseline, or change one hyperparameter and set a new `RUN_NAME` for an experiment.
4. `Runtime > Run all`. The final cell downloads `<RUN_NAME>.zip`.
5. Unzip it into `results/` so you get `results/<RUN_NAME>/...`, then commit.

Runs used in this README, and the one `CONFIG` change each needs:

| Notebook | RUN_NAME | Change from defaults |
|---|---|---|
| 01 | `transformer_baseline` | none |
| 01 | `transformer_proj64` | `input_proj_dim: 64` |
| 01 | `transformer_poolcf` | `pool_data_format: "channels_first"` |
| 01 | `mlp_poolcf` | `pool_data_format: "channels_first"`, `num_transformer_blocks: 0` |
| 02 | `lstm_baseline` | none |
| 02 | `lstm_units64` / `lstm_stacked2` / `lstm_past360` | `lstm_units: 64` / `num_lstm_layers: 2` / `past: 360` |
| 02 | `lstm_baseline_seed1`, `_seed2` | `seed: 1`, `seed: 2` |
| 02 | `lstm_stacked2_seed1`, `_seed2` | `num_lstm_layers: 2` and `seed: 1`, `seed: 2` |

### Build the benchmark tables
```bash
python scripts/collect_results.py --csv
python scripts/layernorm_diagnostic.py transformer_baseline   # needs tensorflow (see Local)
```

### Local (optional)
```bash
pip install -r requirements.txt
jupyter notebook notebooks/
```

### Reproducing trained models
Every run is seeded (`seed = 42`, or `N` for runs named `_seed<N>`) and its exact hyperparameters are stored in `results/<run>/config.json`. Copy them into the notebook's `CONFIG` to retrain, or load `model.weights.h5` into the model built by the notebook.

## 6. Baseline reproduction (Task 1)

Both baselines were run unchanged (official hyperparameters, `seed = 42`) on Google Colab with a Tesla T4, TensorFlow 2.21.0 / Keras 3.13.2.

| Model | Metric | Official example | Ours | Epochs (best / run) | Params | Train time |
|---|---|---|---|---|---|---|
| Transformer (FordA), current official code | Test accuracy | ~0.85 (val ~0.84, 110–120 epochs) | **0.516** | 1 / 11 (early stop) | 29,258 | 3.5 min |
| Transformer (FordA), pre-2024 official code | Test accuracy | ~0.85 | **0.867** | 150 / 150 | 93,130 | 41.7 min |
| LSTM (Jena) | Val MSE (normalized) | not stated | **0.1317** | 10 / 10 | 5,153 | 9.1 min |
| LSTM (Jena) | Val MAE | — | 0.285 normalized ≈ **2.46 °C** | | | |

### Transformer: the baseline did not reproduce

| | |
|---|---|
| ![Transformer loss](figures/transformer_baseline_loss.png) | ![Transformer accuracy](figures/transformer_baseline_accuracy.png) |

- Training loss stayed at ≈ 0.693 (= ln 2, the loss of a random 2-class guess) and training accuracy stayed at 52%, the share of the majority class.
- Validation loss rose slightly from epoch 1, so early stopping (patience 10) ended training after 11 epochs and restored the epoch-1 weights.
- On the test set the model predicts **class 0 for every sample** (confusion matrix `[[681, 0], [639, 0]]`), giving 51.6% accuracy, which is chance level.
- Our code is identical to the current [official source](https://github.com/keras-team/keras-io/blob/master/examples/timeseries/timeseries_classification_transformer.py), so this is not a copying error. However, the ~85 % in the example's text was measured with an older version of that code (see point 3 below).

**Cause (our analysis; confirmed by measurement in the next subsection):** FordA has a single input channel, so every tensor inside the encoder has feature size 1. `LayerNormalization` normalizes over the feature axis, and normalizing a single value always gives 0, so each LayerNorm outputs only its learned bias β, a constant. As a result, the attention branch and the feed-forward branch each add just a constant to the residual stream, and each encoder block computes `inputs + constant`. After `GlobalAveragePooling1D`, the classifier head sees only the mean of the series plus a constant. FordA series are z-normalized (mean ≈ 0), so that input carries no class information, and the model can only learn the class prior. That is exactly what we observe.

### Transformer: testing the explanation

We tested the explanation in four steps.

**1. Direct measurement: confirmed.** [`scripts/layernorm_diagnostic.py`](scripts/layernorm_diagnostic.py) loads the trained baseline weights from `results/transformer_baseline/`, passes 256 test series through the model, and measures how much each `LayerNormalization` layer's input and output vary across series and time steps (the notebook's section 6b does the same for new runs).

| LayerNorm layer | Channels | Input std | Output std | Output value |
|---|---|---|---|---|
| block 1, after attention | 1 | 0.0010 | 2.3e-10 | −0.00263 (= β) |
| block 1, after feed-forward | 1 | 0.2471 | 2.3e-10 | −0.00263 (= β) |
| block 2, after feed-forward | 1 | 0.7091 | 2.3e-10 | −0.00263 (= β) |
| … all 8 layers | 1 | 0.0003–0.71 | 2.3e-10 | −0.00263 (= β) |

Full numbers are in [`results/transformer_baseline/layernorm_diagnostic.json`](results/transformer_baseline/layernorm_diagnostic.json). Every LayerNorm receives an input that varies (std up to 0.71) and outputs the same constant, its bias β, for every series and every time step. The output spread of 2e-10 is float32 rounding. As a result, the model's predicted probability of class 1 is 0.4975 for **all 1,320 test series** (std 5.8e-8), so it cannot separate the classes. This confirms the explanation above: each encoder block computes `inputs + constant`.

**2. Removing the LayerNorm problem is not enough.** `transformer_proj64` adds one pointwise `Conv1D` that projects the 1-channel input to 64 channels before the encoder. Everything else (blocks, heads, head size, dropout, optimizer, seed, early stopping) stays as in the official code. If LayerNorm over one channel were the only problem, this model should learn.

| Run | Input channels to encoder | LayerNorm output std (max) | Pred. prob. std | Test acc | Best epoch / run | Params | Train time |
|---|---|---|---|---|---|---|---|
| transformer_baseline | 1 | 2.3e-10 | 5.8e-8 | 0.516 | 1 / 11 | 29,258 | 3.5 min |
| transformer_proj64 | 64 | 0.25 | 7.3e-6 | 0.516 | 2 / 12 | 1,073,170 | 4.7 min |

| | |
|---|---|
| ![proj64 loss](figures/transformer_proj64_loss.png) | ![proj64 accuracy](figures/transformer_proj64_accuracy.png) |

The projection did what it was meant to do: the LayerNorm outputs now vary (std up to 0.25 instead of 2e-10), so signal passes through the encoder. The model still did not learn. Training accuracy stayed at 49–51 %, validation accuracy stayed at exactly 0.4813 in every epoch, early stopping ended the run after 12 epochs, and on the test set it again predicts class 0 for every series. Its predictions now differ slightly between series (std 7e-6 instead of 6e-8), but far too little to change any decision. The LayerNorm problem is real, but something else also blocks learning.

**3. The ~85 % came from a different pooling layer.** The keras-io history explains the gap. Until January 2024, the official example used `GlobalAveragePooling1D(data_format="channels_first")`. [keras-io PR #1733](https://github.com/keras-team/keras-io/pull/1733) changed it to `"channels_last"`, because FordA's shape `(batch, 500, 1)` is `(batch, steps, features)`. The PR changed only that one line. The ~85 % in the example's text dates from 2021, before the change. The parameter count supports this: the text says the model has under 100k parameters. The pre-2024 version has 93,130, because its first Dense layer receives 500 inputs. The current version has only 29,258.

The two settings send very different inputs to the classifier head:

| `data_format` | Averages over | Head input for FordA | What the head can see |
|---|---|---|---|
| `"channels_last"` (current) | the 500 time steps | `(batch, channels)`, i.e. 1 number per series | only the series mean, which is ≈ 0 for every series |
| `"channels_first"` (before 2024) | the channel axis (size 1) | `(batch, 500)` | every time step |

Combined with the LayerNorm result from step 1, this suggests the old example worked for a surprising reason. Each encoder block computes `inputs + constant`, and `channels_first` pooling passes all 500 steps through unchanged. So the classifier head was effectively an MLP on the raw series, and the Transformer blocks may have contributed nothing to the 85 %. The current `channels_last` pooling also explains why `proj64` failed: averaging over time throws away the order and shape of the series, and an encoder with no positional encoding has little left to classify from.

**4. Testing the pooling explanation: confirmed.** Two runs test it. We wrote down the predictions before running them:

| Run | Change from baseline | Prediction if the explanation is right |
|---|---|---|
| `transformer_poolcf` | `pool_data_format: "channels_first"` (the pre-2024 official code) | about 85 %, as in the example's text |
| `mlp_poolcf` | as above, plus `num_transformer_blocks: 0` (no encoder at all) | about the same as `transformer_poolcf` |

| Run | Encoder blocks | LayerNorm output std (max) | Pred. prob. std | Test acc | Confusion matrix | Best epoch / run | Params | Train time |
|---|---|---|---|---|---|---|---|---|
| transformer_baseline | 4 | 2.3e-10 | 5.8e-8 | 0.516 | `[[681, 0], [639, 0]]` | 1 / 11 | 29,258 | 3.5 min |
| transformer_poolcf | 4 | 1.9e-5 | 0.39 | **0.867** | `[[593, 88], [88, 551]]` | 150 / 150 | 93,130 | 41.7 min |
| mlp_poolcf | 0 | — | 0.39 | **0.873** | `[[603, 78], [89, 550]]` | 148 / 150 | 64,386 | **0.7 min** |

| `transformer_poolcf` | `mlp_poolcf` |
|---|---|
| ![poolcf accuracy](figures/transformer_poolcf_accuracy.png) | ![mlp accuracy](figures/mlp_poolcf_accuracy.png) |
| ![poolcf loss](figures/transformer_poolcf_loss.png) | ![mlp loss](figures/mlp_poolcf_loss.png) |

Both predictions held:

- **The old pooling reproduces the reported accuracy.** Changing that single argument back takes the official model from 51.6 % to 86.7 %, slightly above the ~85 % in the example's text. That one-line change in PR #1733 fully explains the failed reproduction.
- **The Transformer contributes nothing.** With no encoder at all, the model reaches 87.3 %. That is 9 more correct test series out of 1,320, well within test-set noise (the binomial standard error is about ±0.9 points). It has 28,744 fewer parameters and trains **61× faster** (0.7 vs. 41.7 min), because it skips 4 attention blocks over 500 time steps.
- **The encoder is still collapsed in the working model.** In `transformer_poolcf`, every LayerNorm output still has std ≤ 2e-5, while its input has std up to 0.70. The small remaining variation is float32 rounding (amplified by the 1/√ε factor of LayerNorm). So the 4 encoder blocks still only add a constant, exactly as in step 1. The accuracy comes entirely from the MLP head (Dense 128 → Dense 2) reading the 500 raw time steps.
- **Both runs used the full 150-epoch budget** and were still improving at the end (best epoch 150 and 148), so neither has fully converged.

**Conclusion.** The official Keras example, as published from 2021 to 2024, reported ~85 % for a model whose Transformer layers do no work: a 2-layer MLP on the raw series gets the same accuracy. After the January 2024 fix to the pooling axis, the encoder's constant output became the classifier's only input, and the model dropped to chance. The example's stated architecture has never worked as described for single-channel input. A working Transformer here would need more than one channel inside the encoder (as in `proj64`) **and** a pooling step that keeps time information, plus probably a positional encoding. We did not test that combination.

### LSTM: reproduced

| | |
|---|---|
| ![LSTM loss](figures/lstm_baseline_loss.png) | ![LSTM prediction](figures/lstm_baseline_prediction_1.png) |

- Training ran all 10 epochs. The best validation loss came at the **last** epoch (0.1317), and validation loss was still falling (0.1390 → 0.1362 → 0.1317 over epochs 8–10), so the baseline is probably **under-trained**.
- Training MSE (0.0999) is below validation MSE (0.1317). Part of that gap is expected because validation covers different years and seasons than training.
- Validation MAE of 0.285 (normalized) is about **2.5 °C** average error when predicting temperature 12 hours ahead.
- Validation loss was noisy in the first epochs (it rose during epochs 3–5) before improving steadily.
- Note that the example has no separate test set; all LSTM numbers are on the validation split.

## 7. Improvements (Task 2)
**Chosen model: LSTM (Jena Climate forecasting).** The LSTM baseline reproduced correctly, so changes to it can be compared against a working reference. Each run also takes only about 5–15 minutes on a T4. The Transformer baseline did not learn at all (see Section 6), so comparing hyperparameters on it would just compare one chance-level model with another.

Each experiment changes **one** setting from the baseline. Everything else stays fixed: seed 42, the same data split, the same 7 features, 10 epochs, and early stopping with patience 5. All runs therefore get the same training budget, so a model that learns faster is rewarded. This is worth remembering because the baseline was still improving at epoch 10.

| # | Run | Change | Hypothesis | Val MSE | Val MAE (°C) | Δ MSE vs. baseline | Params | Time |
|---|---|---|---|---|---|---|---|---|
| 0 | `lstm_baseline` | — | — | 0.1317 | 2.46 | — | 5,153 | 9.1 min |
| 1 | `lstm_units64` | `lstm_units: 32 → 64` | More capacity per step should fit temperature dynamics better | 0.1523 | 2.63 | **+15.6 % (worse)** | 18,497 | 5.8 min (early-stopped after 6 epochs) |
| 2 | `lstm_stacked2` | `num_lstm_layers: 1 → 2` | A second layer can learn longer-range / more abstract patterns | 0.1242 | 2.39 | **−5.7 % (better)** | 13,473 | 10.7 min |
| 3 | `lstm_past360` | `past: 720 → 360` (5 → 2.5 days of input) | Recent hours matter most for a 12 h forecast, so a shorter window may lose little and train faster | 0.1292 | 2.43 | **−1.9 % (slightly better)** | 5,153 | 9.3 min (not faster) |

## 8. Benchmark summary (Task 3)
All runs: Google Colab, Tesla T4, TensorFlow 2.21.0 / Keras 3.13.2, `seed = 42` unless the run name ends in `_seed<N>`. These tables are generated by `python scripts/collect_results.py`; the raw numbers are in `results/summary.csv`.

### Transformer classification (FordA)

| Run | Change vs. baseline | Test acc | Test loss | Best val acc | LayerNorm output std | Pred. prob. std | Best epoch | Epochs run | Params | Train time (min) |
|---|---|---|---|---|---|---|---|---|---|---|
| transformer_baseline | — (current official code) | 0.5159 | 0.6930 | 0.4813 | 2.33e-10 | 5.81e-08 | 1 | 11 | 29,258 | 3.45 |
| transformer_proj64 | 1→64-channel input projection | 0.5159 | 0.6929 | 0.4813 | 0.2516 | 7.26e-06 | 2 | 12 | 1,073,170 | 4.74 |
| transformer_poolcf | `channels_first` pooling (pre-2024 official code) | 0.8667 | 0.3243 | 0.8807 | 1.92e-05 | 0.3949 | 150 | 150 | 93,130 | 41.66 |
| mlp_poolcf | as `poolcf`, 0 encoder blocks | **0.8735** | **0.3132** | 0.8710 | — | 0.3934 | 148 | 150 | 64,386 | **0.68** |

### LSTM forecasting (Jena Climate), ranked by validation MSE

| Rank | Run | Change vs. baseline | Val MSE | Val MAE (°C) | Δ MSE | Best epoch | Epochs run | Params | Train time (min) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | lstm_stacked2 | 2 LSTM layers | **0.1242** | **2.39** | −5.7 % | 10 | 10 | 13,473 | 10.70 |
| 2 | lstm_past360 | 360-record input window | 0.1292 | 2.43 | −1.9 % | 10 | 10 | 5,153 | 9.31 |
| 3 | lstm_baseline | — | 0.1317 | 2.46 | — | 10 | 10 | 5,153 | 9.07 |
| 4 | lstm_units64 | 64 hidden units | 0.1523 | 2.63 | +15.6 % | 1 | 6 | 18,497 | 5.77 |

| Baseline | 64 units | 2 stacked layers | 360-record window |
|---|---|---|---|
| ![](figures/lstm_baseline_loss.png) | ![](figures/lstm_units64_loss.png) | ![](figures/lstm_stacked2_loss.png) | ![](figures/lstm_past360_loss.png) |

### Naive baselines: how much does the LSTM learn?

Two trivial forecasts, scored on exactly the same 118,352 validation windows and targets as the LSTM (notebook section 4b; no training involved, so these numbers are exact):

| Method | Val MSE | Val MAE (°C) | MAE vs. daily persistence |
|---|---|---|---|
| Persistence: last input value (13 h before target) | 0.4302 | 4.39 | +70 % |
| Daily persistence: value 24 h before target | 0.1534 | 2.59 | — |
| LSTM baseline | 0.1317 | 2.46 | −4.9 % |
| LSTM stacked (best config, seed 42) | 0.1242 | 2.39 | −7.8 % |
| LSTM stacked, mean of 3 seeds | 0.1219 | 2.37 | −8.7 % |

"Temperature now" is a poor 12 h forecast (4.39 °C): 13 h later is usually the opposite part of the day/night cycle. "Same hour yesterday" already reaches 2.59 °C, because the daily cycle explains most of the variation. The LSTM baseline beats it by only 0.13 °C (−4.9 % MAE, −14 % MSE), and the best stacked model by 0.20 °C. Most of the LSTM's apparent accuracy therefore comes from learning the daily cycle, which a one-line rule already captures. The skill it adds on top is real but small, and our improvements (−5.7 % MSE for stacking) should be judged against that small margin, not against the 2.46 °C total.

### Seed repeats

To estimate run-to-run noise, the baseline and the best model (stacked) were each trained with two more seeds. Only `seed` changed.

| Run | Seed | Val MSE | Val MAE (°C) | Best epoch / run |
|---|---|---|---|---|
| lstm_baseline | 42 | 0.1317 | 2.463 | 10 / 10 |
| lstm_baseline_seed1 | 1 | 0.1337 | 2.471 | 2 / 7 (early-stopped) |
| lstm_baseline_seed2 | 2 | 0.1322 | 2.462 | 10 / 10 |
| **mean ± std** | | **0.1325 ± 0.0011** | **2.465 ± 0.005** | |

| Run | Seed | Val MSE | Val MAE (°C) | Best epoch / run |
|---|---|---|---|---|
| lstm_stacked2 | 42 | 0.1242 | 2.388 | 10 / 10 |
| lstm_stacked2_seed1 | 1 | 0.1216 | 2.353 | 9 / 10 |
| lstm_stacked2_seed2 | 2 | 0.1199 | 2.353 | 10 / 10 |
| **mean ± std** | | **0.1219 ± 0.0021** | **2.365 ± 0.020** | |

- **The stacked model's improvement is not seed noise.** Every stacked run (worst: 0.1242) beats every baseline run (best: 0.1317). The means differ by 0.0106 (−8.0 % val MSE, −0.10 °C MAE), about 5 times the larger of the two seed standard deviations (Welch's t ≈ 7.7 with 3 runs each).
- **The single-seed comparison understated the gain.** Seed 42 was the stacked model's worst run, so the −5.7 % reported in Section 7 is conservative. Averaged over seeds, the improvement is −8.0 %.
- **Seed noise is small but not identical across configurations.** The baseline varies by ±0.0011 (under 1 % of the val MSE) and the stacked model by ±0.0021. The 64-unit model (0.1523) is far outside either range. The single-seed short-window model (0.1292) is about 3 baseline std below the baseline mean, which suggests a real but small gain. It was not repeated, so that is less certain.
- **Early stopping makes some runs fragile.** With seed 1, validation loss reached its minimum at epoch 2, then rose for 5 epochs, and early stopping (patience 5) ended the run at epoch 7. The final result was still close to the other seeds (0.1337), but this is the same pattern that cut short `lstm_units64` (Key findings, point 2).
- **Caveat:** the seed-42 runs of the other configurations are single runs, so their own noise is assumed to match the baseline's.

### Key findings
1. **Depth helped; width did not.** Both changes added parameters, but in opposite directions. Going from 32 to 64 hidden units (3.6× the parameters) made validation MSE 15.6 % worse. Stacking a second 32-unit layer (2.6× the parameters) made it 5.7 % better, and 8.0 % better on average over 3 seeds. How capacity is added mattered more than how much.
2. **The wider model fits the training data faster but generalizes worse.** At every epoch, `lstm_units64` had lower training loss than the baseline but higher validation loss. Its best validation loss came at epoch 1; validation loss then rose for several epochs, so early stopping (patience 5) ended the run after epoch 6 while validation loss was falling again. Part of its poor result therefore comes from early stopping cutting it off, not only from the model itself.
3. **The stacked model trained the most smoothly.** Its validation loss fell in almost every epoch, without the rise in epochs 3–5 that the baseline and the 64-unit model showed. Its final training MSE was almost the same as the baseline's (0.0996 vs. 0.0999), so the improvement shows up on unseen years rather than as a better fit to the training data.
4. **Five days of history is more than a 12-hour forecast needs.** Halving the input window to 2.5 days did not hurt and was slightly better (−1.9 %). However, our second hypothesis was wrong: training was **not** faster (9.3 vs. 9.1 min), even though each input sequence is half as long. The number of training windows barely changes, and the time is probably dominated by the data pipeline rather than the LSTM itself.
5. **Most runs were still improving at epoch 10.** The baseline (seeds 42 and 2), the stacked model (seeds 42 and 2; seed 1 at epoch 9), and the short-window model all reached their best validation loss at or near the final epoch. The 10-epoch budget is limiting, so these LSTM results are under-trained. The exception is the baseline with seed 1, which early stopping ended at epoch 7.
6. **A baseline that does not reproduce is still a result.** The official Transformer code stayed at chance level in our environment. Section 6 shows why: with one input channel, every LayerNorm outputs a constant, so the trained model gives every test series the same prediction. Fixing the LayerNorm problem alone did not help. The example's reported accuracy comes from an older version with a different pooling layer. Restoring that layer gives 86.7 %, but the encoder is still collapsed. With the encoder removed entirely, the model reaches 87.3 % in 0.7 instead of 41.7 minutes. Following up a failed reproduction showed that the official example's accuracy never depended on its Transformer.
7. **The LSTM's margin over a trivial forecast is small.** "Same hour yesterday" scores 2.59 °C MAE without any training. The LSTM baseline improves on that by 0.13 °C and the best model by 0.20 °C. Most of the forecasting skill comes from the daily cycle, which the naive rule already captures.

### Limitations
- **Few seeds.** Only the LSTM baseline and the stacked model were repeated (3 seeds each). The other LSTM configurations and all Transformer runs were trained once. Three seeds give only a rough estimate of the spread.
- **Transformer runs hit the epoch limit.** `transformer_poolcf` and `mlp_poolcf` were still improving at epoch 150, so their final accuracy may be slightly higher with longer training. The comparison between them is fair, since both had the same budget.
- **Short, fixed training budget.** With 10 epochs, the comparison favors models that learn quickly. A longer run might change the ranking, especially for the 64-unit model that was early-stopped.
- **Validation only.** The LSTM example has no separate test set, and the same validation split was used both for checkpoint selection and for reporting, so the reported numbers are slightly optimistic.
- **Only simple naive baselines.** We compared against two persistence rules, not against stronger classical forecasts (e.g. a seasonal ARIMA or a linear model on the same window), which could narrow the LSTM's margin further.
- **Hardware variability.** Training times are from a shared Colab T4 and may vary between sessions.

## 9. Questions (Task 4)

**Which model did you find easier to understand and why?**

I find the LSTM easier to understand. Its structure matches that of a time series, by keeping the past one hour at a time, keeping a running memory, and outputting one number at the end. The whole model is LSTM(32) → Dense(1), about 5,000 parameters, and you can follow the shape of the data through every step: `(batch, 120, 7)` → `(batch, 32)` → `(batch, 1)`. The training curves were also easy to interpret, since lower MSE simply means a smaller temperature error that we could convert back to degrees Celsius.

The Transformer has more parts: multi-head attention, head size versus number of heads, residual connections, LayerNorm, a feed-forward block made of 1×1 convolutions, and global pooling. Attention has no built-in sense of time order, so it is less obvious how the model uses the sequence. The failed reproduction is an example. We could not see the cause from the training curves, which were simply flat. Finding it required tracing the tensor shapes through every layer, which showed that LayerNorm over a single feature removes all of the signal. That made us understand the architecture better, but it also showed how easy it is to build a Transformer that looks correct and does not work. It also shows how hard it is to tell whether one works: the older version of the example reached 87 %, yet removing its Transformer layers gave the same accuracy. Without that ablation, a good score would have looked like evidence that attention was doing the work.

**What improvement did you try, and what did you learn from it?**

We made three single-change experiments on the LSTM: doubling the hidden size (32 → 64), stacking two LSTM layers, and halving the input window (5 → 2.5 days).

- **Bigger is not automatically better.** Doubling the width more than tripled the parameters and made validation error 15.6 % worse. The model fit the training years faster but did worse on the validation years, and its noisy validation loss caused early stopping to end training after six epochs. Stacking a second layer added fewer parameters and was our best result (−5.7 % MSE, 2.39 °C MAE), with the smoothest validation curve. The way capacity is added matters.
- **Check every part of a hypothesis.** We expected the shorter window to lose a little accuracy but train faster. The opposite happened: accuracy was slightly better, and training time did not change. Training time was dominated by the number of windows and the data pipeline, not by sequence length.
- **Change one thing at a time and keep everything else fixed.** Fixing the seed, data split, and epoch budget made the runs comparable. Recording the full training history, not just the final number, let us explain *why* a run was better or worse, for example the early-stopping effect on the 64-unit model. We also learned the limits of this setup: with one seed and 10 epochs, small differences such as −1.9 % should not be over-interpreted. Repeating runs with more seeds settled the stacked result: every stacked seed beat every baseline seed, and its average gain (−8.0 %) was larger than the single-seed estimate.

## 10. Team contributions
| Member | Contributions |
|---|---|
| river-kris (Student ID: 29747219) | hardware setup, model training, project guidance |
| Claude Opus 5.5 | code implementation and assistance |

## 11. References
- T. Ntakouris, *Timeseries classification with a Transformer model*, Keras examples. https://keras.io/examples/timeseries/timeseries_classification_transformer/
- P. Attri, Y. Sharma, K. Takach, F. Shah, *Timeseries forecasting for weather prediction*, Keras examples. https://keras.io/examples/timeseries/timeseries_weather_forecasting/
- A. Vaswani et al., *Attention Is All You Need*, NeurIPS 2017.
- S. Hochreiter, J. Schmidhuber, *Long Short-Term Memory*, Neural Computation, 1997.
- FordA dataset, UCR Time Series Classification Archive.
- Jena Climate dataset, Max Planck Institute for Biogeochemistry.
