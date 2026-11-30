# meta-diagnose

**A meta-learning tool that diagnoses *why* a machine-learning pipeline is struggling on tabular data.**

Give it a table (CSV, Excel, JSON or Parquet) and the name of the target column. It trains a quick model, takes measurements, and reports which data problems are likely present: class imbalance, missing values, leakage, label noise, outliers or redundant features.

## Why this exists

When a model performs badly, the usual answer is "try another model." Often the real problem is the data. This project asks a different question: **can we learn to recognise data problems from the way a model behaves on them?**

The key idea is that we can create the training labels ourselves. Take a healthy dataset, deliberately damage it in a known way, and we know the ground truth for free. Repeat this across many datasets and severities, record what the damage looks like from the outside, and train detectors on those records.

## How it works

The project has three layers. Two are built.

| Layer | Role | Status |
|---|---|---|
| **Layer 1: patients** | Damage real datasets in controlled ways, train a model on each damaged copy, record "symptoms" | Built |
| **Layer 2: doctor** | Learn from the symptoms to answer "which problem is present?" | Built |
| **Layer 3: treatment** | Recommend and test fixes | **Not built** (future work) |

**The data.** 17 real binary-classification datasets (OpenML / scikit-learn), sliced randomly to at most 3,000 rows. Each slice is run under 29 conditions: clean, plus 7 flaws x 4 severities. This gives 1,475 runs, plus 204 extra clean runs, for **1,679 training rows**.

**The 7 flaws:** imbalance, missing values, leakage, feature noise, label noise, outliers, redundancy.

**The symptoms (20 measurements per run).** They fall into four groups: dataset statistics, model-behaviour statistics, error statistics, and five "probe" symptoms (for example, how often a cross-validated model confidently disagrees with the given label). The probes did most of the work.

**The detectors.** One yes/no Random Forest per flaw. A detector "fires" when its confidence passes a threshold. Three sensitivity settings are offered: sensitive (0.3), balanced (0.5), strict (0.7). A dataset where no detector fires is reported as looking healthy.

## Results

All numbers come from **leave-one-dataset-out** cross-validation: the detectors are always tested on a dataset they never saw during training. This matters because otherwise a model can simply recognise a dataset's fingerprint.

### How well can each flaw be detected?

Area under the ROC curve (AUC) for "this flaw" versus "healthy data". 1.0 is perfect and 0.5 is a coin flip.

| Flaw | AUC vs healthy | Reading |
|---|---|---|
| Imbalance | 1.00 | Near-direct measurement |
| Missing values | 1.00 | Near-direct measurement |
| Redundancy | 0.99 | Very strong |
| Outliers | 0.97 | Very strong |
| Leakage | 0.85 | Moderate |
| Label noise | 0.83 | Moderate |
| Feature noise | 0.57 | Near chance, **detector retired** |

![Detection by severity](docs/figures/1_detection_by_severity.png)

Mild damage looks a lot like healthy data. Adding more healthy data only moved results along the same trade-off curve, it did not escape it.

![Trade-off curve](docs/figures/2_tradeoff_curve.png)

### Final exam on real datasets never used in training

Real datasets that already have these problems naturally (no injection):

- **Imbalance:** fired on 10 of 10 truly imbalanced datasets, with 0 of 8 false alarms.
- **Missing values:** fired on 3 of 3 datasets with real missing values (2 of 3 at the strict threshold), with 0 of 16 false alarms.
- **Leakage, outliers, redundancy:** did not fire on any of the 19 natural datasets. This shows no false alarms, but these three flaws could not be checked for true positives on real data, because the natural datasets have no ground-truth labels for them.

![Natural exam](docs/figures/3_natural_exam.png)

![What can be diagnosed](docs/figures/4_what_can_be_diagnosed.png)

Full tables: [docs/results_tables.md](docs/results_tables.md).

## What it can and cannot diagnose

- **Can, reliably:** imbalance, missing values, redundancy, outliers.
- **Can, with caveats:** leakage and label noise. Mild cases overlap with healthy data, and the label-noise alarm can also fire on datasets that are simply hard.
- **Cannot:** feature noise. The detector was at chance level (AUC 0.57) and was removed from the deployed tool.

## Limitations (honest list)

- **Feature noise was retired after seeing test results.** That is a design decision informed by the test data, so the remaining numbers are slightly optimistic.
- **Thresholds are not tuned with nested validation.** The 0.3 / 0.5 / 0.7 values are fixed round numbers.
- **The rule-based baseline was never tuned**, so comparisons against it are loose.
- **Model-behaviour symptoms added nothing.** The probes carry the result.
- **The real-data exam is small.** Only 3 natural datasets had missing values, and leakage / outliers / redundancy have no natural positives.
- **4 runs failed** on tiny datasets at the 0.02 minority share (a single minority row). They are excluded.
- **One model family (Random Forest)** and **binary classification only.** Multi-class and regression are not covered.
- **Numeric columns only.** Non-numeric columns are dropped by the diagnosis tool.
- **Layer 3 (treatment) is not built.** The tool diagnoses. It does not fix.

## Quick start

```bash
git clone https://github.com/Devagg546/meta-diagnose.git
cd meta-diagnose
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

python -m src.diagnose data/raw/diabetes.csv --target Outcome
```

Options: `--sensitivity sensitive|balanced|strict` (default balanced).

The trained detectors are already saved in `models/detectors.joblib`, so you do not need to re-run the experiments to use the tool.

## Reproduce everything

```bash
python -m src.data_loader                # 8 base datasets
python -m src.data_loader_extra          # 9 extra datasets
python -m src.data_loader_natural        # real-data exam sets
python -m src.layer1.run_experiments     # damaged copies + symptoms (slow)
python -m src.layer1.run_clean_extra     # extra clean runs
python -m src.layer2.train_doctor        # baselines, leave-one-dataset-out
python -m src.layer2.train_detectors     # per-flaw detectors, evaluation
python -m src.layer2.final_detectors     # save models/detectors.joblib
python -m src.layer2.natural_exam        # real-data exam
python -m src.make_figures               # figures and tables
```

## Project layout

```
src/
  data_loader*.py       dataset download and cleaning
  flaws/                the 7 flaw injectors
  layer1/               conditions, symptoms, experiment runner
  layer2/               doctor baselines, detectors, natural exam
  diagnose.py           command-line tool
  make_figures.py       figures and result tables
models/detectors.joblib trained detectors
results/                CSV outputs
docs/                   figures and tables
```

## Future work

- **Layer 3:** map each diagnosis to candidate fixes and measure which ones actually help.
- Tune thresholds with nested cross-validation.
- Find a better signal for feature noise, or confirm it is undetectable from these symptoms.
- Extend to multi-class, regression and more model families.
- Add natural examples for leakage, outliers and redundancy.