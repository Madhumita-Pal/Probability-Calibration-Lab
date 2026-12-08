# Probability Calibration Lab

An interactive machine learning workbench for training classification models, applying post-hoc probability calibration (**Platt Scaling** and **Isotonic Regression**), evaluating calibration quality with **Reliability Diagrams** and **Expected Calibration Error (ECE)**, and analyzing how calibrated probabilities affect real-world threshold decisions.

---

## Table of Contents

1. [Core Purpose & Methodology](#core-purpose--methodology)
2. [Top Navigation Bar](#top-navigation-bar)
3. [Left Panel — Datasets & Classifiers](#left-panel--datasets--classifiers)
4. [Center Stage — Visualizations, Simulators & Report](#center-stage--visualizations-simulators--report)
5. [Right Panel — Experiment Parameters & Live Utility](#right-panel--experiment-parameters--live-utility)
6. [Algorithms & Metrics Reference](#algorithms--metrics-reference)
7. [Project Structure & Development](#project-structure--development)

---

## Core Purpose & Methodology

Standard classifiers often produce poorly calibrated probabilities even when they rank instances well (high ROC-AUC):
- **Tree Ensembles (Random Forest)** average noisy leaf proportions, pulling scores away from `0` and `1` (underconfident S-shaped curve).
- **Generative Models (Gaussian Naive Bayes)** double-count correlated features, pushing scores sharply toward `0` and `1` (overconfident extremes).

To prevent data leakage, the workbench splits every dataset into three disjoint partitions using a deterministic seeded shuffle:
1. **Training Split (50% default):** Fits the base classifiers (`Logistic Regression`, `Random Forest`, `Gaussian Naive Bayes`).
2. **Calibration Validation Split (15%–35%, default 25%):** Fits post-hoc **Platt Scaling** and **Isotonic Regression (PAVA)** strictly on out-of-sample raw scores.
3. **Holdout Test Split (remaining 15%–35%, default 25%):** Evaluates all uncalibrated and calibrated metrics, reliability diagrams, and decision utilities.

---

## Top Navigation Bar

| Control | Type | What It Does |
| :--- | :--- | :--- |
| **Probability Calibration Lab** | Brand link | Smooth-scrolls back to the `#overview` hero and KPI summary grid. |
| **Overview** | Nav button | Scrolls to the active dataset overview and 4-cell KPI summary strip. |
| **Reliability** | Nav button | Scrolls to the Reliability Curves & Probability Distribution Histogram (`#reliability-diagrams`). |
| **Threshold** | Nav button | Scrolls to the Decision Utility & Risk Thresholds simulator (`#threshold-risk`). |
| **Report** | Nav button | Scrolls to the synthesized Technical Findings & Decision Implications report (`#technical-report`). |
| **Export JSON Metrics** | Primary action button | Downloads `<dataset_id>_calibration_metrics.json` containing dataset split counts, current experiment hyperparameters, Platt $(A, B)$ parameters, Isotonic knot counts, and test metrics (`ece`, `mce`, `brier`, `logLoss`, `rocAuc`) for all 3 models across all 3 regimes. |

---

## Left Panel — Datasets & Classifiers

### `01. Dataset Domain`

Select any built-in benchmark dataset or upload a custom CSV. Each built-in dataset contains **2,400 samples** and **6 correlated domain features** with realistic non-linear log-odds:

| Dataset Option | Domain | Target Event | Decision Context (Default Cutoff) |
| :--- | :--- | :--- | :--- |
| **Clinical Sepsis & Triage Risk** | Healthcare | 48h Sepsis Event vs. Stable | Initiate Rapid Sepsis Protocol & ICU Consult (`τ = 30%`, TP `+$18,500`, FP `-$2,400`, FN `-$24,000`) |
| **Card-Not-Present Fraud Scoring** | Finance | Fraudulent vs. Legitimate | Block Transaction & Trigger Fraud Review (`τ = 25%`, TP `+$950`, FP `-$85`, FN `-$1,100`) |
| **B2B Subscription Churn Risk** | Marketing | Churned vs. Retained | Deploy Retention Credit & Executive Outreach (`τ = 35%`, TP `+$4,200`, FP `-$650`, FN `-$4,800`) |

- **Upload CSV** button: Opens a file picker accepting `.csv` files.
  - **Requirements:** Header row + at least 60 valid numeric rows, at least 2 numeric feature columns, and a binary target in the **last column** (`1`/`0`, `true`/`false`, or `yes`/`no`) with at least 5 positive and 5 negative rows.
  - Successfully parsed datasets are appended directly to the dataset selector list and activated automatically.

### `02. Model Selection`

Displays all three classifiers trained in real time on the active dataset's training split, along with each model's raw uncalibrated ECE badge and description when selected:

| Model Option | Implementation Details | Typical Calibration Behavior |
| :--- | :--- | :--- |
| **Logistic Regression (L2)** | Standardized features trained with L2-regularized binary cross-entropy using the Adam optimizer (`320` epochs). | Strong linear baseline; miscalibrates on non-linear interaction terms. |
| **Random Forest Ensemble** | Bootstrapped ensemble of CART decision trees using Gini impurity splits, random feature subspace (`round(sqrt(d))`), and `minSamplesLeaf = 3`. | Leaf averaging pulls probabilities inward from `0` and `1` (underconfidence). |
| **Gaussian Naive Bayes** | Per-class feature means and smoothed variances with log-likelihood posteriors. | Violated independence assumptions double-count evidence, causing extreme overconfidence near `0` and `1`. |

---

## Center Stage — Visualizations, Simulators & Report

### Hero & 4-Cell KPI Summary Grid (`#overview`)
Displays the active domain, split counts, test positive rate, and 4 live holdout metrics comparing the active calibrated regime against the raw uncalibrated baseline:
- **Calibrated ECE** (with raw ECE and `%` error reduction)
- **Brier Score** (with raw Brier and Reliability component)
- **Log Loss** (with raw Log Loss and Maximum Calibration Error `MCE`)
- **ROC-AUC** (with raw ROC-AUC, proving monotonic calibration preserves rank discrimination)

### `01. Reliability Curve & Score Density` (`#reliability-diagrams`)
- **Calibration Regime Toggle (`Uncalibrated` | `Platt` | `Isotonic`):** Selects the active regime used to draw residual gap bars and KPI comparisons.
- **View Mode Toggle (`Overlay` | `Side-by-Side`):**
  - `Overlay`: Plots all three curves together (Amber dashed = Uncalibrated, Signal Orange = Platt Scaling, Teal = Isotonic PAVA) alongside a 10-bin **Predicted Probability Histogram** comparing sample density before and after calibration.
  - `Side-by-Side`: Places the *Before Calibration* and *After Calibration* reliability plots next to each other.
- **Interactive Crosshair & Bin Inspector:** Hovering over the chart snaps a vertical crosshair to the nearest populated bin and displays `[lower, upper]`, bin count `n`, mean predicted probability, observed positive frequency, and `|Δ|` residual error.

### `02. Transfer Function` — Learned Calibration Mapping
Plots the learned mapping $f(p_{\text{raw}}) \rightarrow p_{\text{calibrated}}$ for both **Platt Sigmoid** (displaying fitted parameters $A$ and $B$) and **Isotonic PAVA** (displaying the number of monotonic knots), plus actual test outcomes (`0`/`1`) along the bottom and top axes as rug ticks.

### `03. Cross-Classifier Comparison`
Horizontal bar comparison of raw, Platt, and Isotonic ECE across Logistic Regression, Random Forest, and Naive Bayes, plus ROC-AUC. Clicking any model card switches the active classifier across the entire workbench.

### `04. Benchmark Matrix`
Complete 9-row table (`3 classifiers × 3 regimes`) reporting **ECE**, **MCE**, **Brier**, **LogLoss**, **ROC-AUC**, and **ECE Δ** vs. raw. Clicking any row selects that classifier and calibration regime.

### `05. Decision Utility & Risk Thresholds` (`#threshold-risk`)
Demonstrates how calibrated probabilities improve threshold-based operational decisions:
- **Threshold (`τ`) Slider (`5%`–`95%`):** Sets the probability cutoff at which the system triggers an intervention ($P(y=1) \ge \tau$). Synced with the Right Panel utility gain readout and Instance Probe cutoff marker.
- **Set Bayes Optimal Button:** Automatically sets $\tau$ to the theoretical cost-optimal cutoff:
  $$\tau^* = \frac{C_{\text{FP}}}{B_{\text{TP}} + C_{\text{FP}} + C_{\text{FN}}}$$
- **TP Value ($), FP Cost ($), FN Loss ($) Inputs:** Customize the payoff/cost matrix for True Positives, False Positives, and False Negatives.
- **Regime Outcome Table:** Compares total flagged interventions, `FP/FN` counts, and **Net Value ($)** across Uncalibrated, Platt, and Isotonic scores.
- **Net Utility Sweep Chart:** Plots Expected Net Utility across thresholds $\tau \in [5\%, 95\%]$ for all three regimes, marking both the active threshold and Bayes-optimal $\tau^*$.

### `06. Instance Probe` — Single-Record Probability Inspector
- **Record Selector Dropdown:** Pick from the first 30 holdout test records (showing record ID and true label).
- **Feature Sliders:** Adjust any input feature slider in real time to simulate counterfactual cases.
- **Live Output Comparison:** Shows **True Label**, **Hard 0.50 Class**, and horizontal probability bars for **Uncalibrated Raw**, **Platt Scaled**, and **Isotonic PAVA** scores relative to the active decision cutoff marker, flagging whenever calibration flips the operational decision.

### `07. Technical Findings` (`#technical-report`)
- Dynamically synthesizes a 3-part report grounded in the active dataset's empirical metrics:
  1. **Empirical Comparison** (comparing Logistic Regression, Random Forest, and Naive Bayes raw vs. calibrated performance)
  2. **Platt vs. Isotonic** (percentage ECE reductions and parametric vs. non-parametric trade-offs)
  3. **Decision Trustworthiness** (why calibration bridges rank ordering and threshold risk assessment)
- **Download Report (.MD)** button: Exports the complete Markdown report including the benchmark metrics table as `<dataset_id>_calibration_report.md`.

---

## Right Panel — Experiment Parameters & Live Utility

| Control / Readout | Range / Options | Effect |
| :--- | :--- | :--- |
| **Reliability Bins** | Slider: `6` to `15` (default `10`) | Controls the number of bins $M$ used in reliability diagrams, ECE, and MCE calculations. |
| **Binning Strategy** | `Uniform` \| `Quantile` | `Uniform` creates equal-width probability intervals $[0, 1/M], \dots$; `Quantile` creates equal-sample-count bins. |
| **Calibration Split** | Slider: `15%` to `35%` (default `25%`) | Adjusts the fraction of data allocated to the calibration validation fold (remainder goes to holdout test). |
| **Forest Trees** | Slider: `15` to `80` (default `45`) | Sets the number of bootstrapped CART trees in the Random Forest classifier. |
| **Forest Max Depth** | Slider: `3` to `8` (default `5`) | Sets maximum depth per tree in the Random Forest classifier. |
| **Calibrated Utility Gain** | Live readout (`$`) | Shows real-time net value difference between the active calibrated regime (Platt or Isotonic) and raw uncalibrated scores at the active threshold $\tau$. |
| **Resample & Retrain** | Button (displays active seed) | Advances the PRNG seed, re-shuffles the 3-way dataset split, and retrains all classifiers and calibrators. |

---

## Algorithms & Metrics Reference

- **Platt Scaling (`src/ml/calibration.ts`):** Fits $P(y=1 \mid z) = \frac{1}{1 + \exp(A z + B)}$ on validation log-odds $z = \log\left(\frac{p_{\text{raw}}}{1 - p_{\text{raw}}}\right)$ using stabilized Newton-Raphson with backtracking line search and out-of-sample target smoothing ($t_+ = \frac{N_+ + 1}{N_+ + 2}$, $t_- = \frac{1}{N_- + 2}$).
- **Isotonic Regression (`src/ml/calibration.ts`):** Runs the **Pool Adjacent Violators Algorithm (PAVA)** on sorted validation predictions to build a non-decreasing step function, interpolating linearly between block centroids at inference time.
- **Evaluation Metrics (`src/ml/metrics.ts`):**
  - **ECE (Expected Calibration Error):** $\sum_{m=1}^M \frac{|B_m|}{n} \lvert \text{acc}(B_m) - \text{conf}(B_m) \rvert$
  - **MCE (Maximum Calibration Error):** $\max_m \lvert \text{acc}(B_m) - \text{conf}(B_m) \rvert$
  - **Brier Score & Murphy Decomposition:** $\frac{1}{n}\sum (p_i - y_i)^2 = \text{Reliability} - \text{Resolution} + \text{Uncertainty}$
  - **Log Loss:** $-\frac{1}{n}\sum [y_i \log(p_i) + (1 - y_i)\log(1 - p_i)]$
  - **ROC-AUC:** Exact Mann-Whitney $U$ statistic with average-rank tie handling.

---

## Project Structure & Development

```text
/
├── index.html                        # Entry HTML & Google Fonts (Syne, Space Mono, IBM Plex Sans)
├── metadata.json                     # App metadata
├── package.json                      # Dependencies & scripts
├── src/
│   ├── index.css                     # Tailwind CSS v4 & Variation 2 dark theme tokens
│   ├── main.tsx                      # React root mount
│   ├── App.tsx                       # 3-column workbench shell, state orchestration, JSON export
│   ├── ml/
│   │   ├── types.ts                  # Shared ML, metric, and dataset interfaces
│   │   ├── datasets.ts               # Healthcare, Finance, Marketing generators & CSV parser
│   │   ├── models.ts                 # Logistic Regression, Random Forest, Gaussian Naive Bayes
│   │   ├── calibration.ts            # Platt Scaling & Isotonic Regression (PAVA)
│   │   ├── metrics.ts                # ECE, MCE, Brier decomposition, Log Loss, ROC-AUC
│   │   └── pipeline.ts               # 3-way split, training, calibration & holdout evaluation
│   └── components/
│       ├── ReliabilityDiagram.tsx    # Reliability plots, residual bars, histogram & bin probe
│       ├── CalibrationShiftPlot.tsx  # Mapping curves & cross-model ECE bars
│       ├── MetricsTable.tsx          # 3x3 benchmark comparison matrix
│       ├── DecisionSimulator.tsx     # Threshold payoff matrix & expected utility sweep
│       ├── SampleInspector.tsx       # Feature sliders & single-record probability probe
│       └── TechnicalReport.tsx       # Synthesized empirical report & Markdown export
```

### Commands

```bash
# Install dependencies
npm install

# Start development server on port 3000
npm run dev

# Type-check with TypeScript
npm run lint

# Build production bundle
npm run build
```
