# Methods

[Home](Home) | [Data](Data) | **Methods** | [Results](Results) | [Discussion](Discussion)

Code for this page: [`src/model.py`](https://github.com/ritheeshkramakrishnan/final-project-2600/blob/main/src/model.py).

## Experimental Setup

- **Train/test split:** 80/20, *stratified* on `DEFAULT` so both sets keep the 22.1% default rate (24,000 train / 6,000 test). `random_state = 42` for reproducibility.
- **The test set is touched once.** We do all tuning, including choosing the decision threshold, with 5-fold stratified cross-validation on the training set. Otherwise the reported test scores would be optimistic.
- **Baseline:** a majority-class model that always predicts "no default." It scores 77.9% accuracy, 0% recall, and AUC 0.50. Any useful model has to beat it on the metrics below, not on accuracy.

## Evaluation Metrics and Why

| Metric | What it measures | Why we use it here |
|---|---|---|
| **ROC-AUC** (primary) | Probability that a random defaulter is ranked above a random non-defaulter | It doesn't depend on a threshold, and it isn't fooled by the 78/22 imbalance. |
| **PR-AUC** (average precision) | Area under the precision-recall curve | It focuses on the minority class. A random model scores the base rate, 0.22, not 0.5. |
| **Recall** | Share of actual defaulters the model flags | A missed defaulter is the expensive mistake for a bank. |
| **Precision** | Share of flagged clients who actually default | Too many false alarms annoy good customers and waste review time. |
| **F1** | Harmonic mean of precision and recall | Used to choose each model's decision threshold. |

**Threshold selection.** Both models output a probability. Instead of assuming 0.5, we picked the threshold that maximized F1 on *out-of-fold* training predictions (`cross_val_predict`), then applied it unchanged to the test set.

**Is the difference real?** We drew 1,000 bootstrap resamples of the test set and computed AUC(RF) − AUC(LR) on each one, which gives a 95% confidence interval for the gap.

## Method 1: Logistic Regression

**How it works.** Logistic regression models the log-odds of default as a weighted sum of the features:

$$\log\frac{P(\text{default})}{1 - P(\text{default})} = \beta_0 + \beta_1 x_1 + \dots + \beta_{31} x_{31}$$

Training finds the β that maximize the likelihood of the observed labels. An L2 penalty, controlled by C, shrinks the weights.

**Why it is a reasonable candidate.**
- **It is the industry standard.** Traditional credit scorecards are logistic regressions with binned inputs. If a more complex model can't beat it, the complexity isn't justified.
- **It is directly interpretable.** With standardized inputs, each β is the change in log-odds per one standard deviation of that feature. You can explain a denial to a regulator with it.
- **It fits the data well enough to be a fair test.** Several key relationships are close to monotonic. For example, default rate falls steadily across credit-limit deciles.

**Known limitation going in.** It can only represent effects that are additive in the log-odds. The [Data](Data) page shows a case where that assumption fails: utilization raises risk for clients who are current but not for clients already two or more months late. The model would need hand-built interaction terms to capture that.

**Configuration.**
- `StandardScaler` → `LogisticRegression(class_weight="balanced")`. Scaling is required, because otherwise the L2 penalty treats features on different scales unequally. Class weighting up-weights the minority class so the model doesn't settle on predicting "no default."
- C was tuned over {0.001, 0.01, 0.1, 1, 10} by 5-fold CV AUC. **Best: C = 0.01**, a fairly strong penalty. That makes sense given how correlated the six monthly bill columns are (r up to 0.95).

## Method 2: Random Forest

**How it works.**
- Each tree is grown on a bootstrap sample of the training data.
- At every split, the tree considers only a random subset of features and picks the split that best separates defaulters from non-defaulters (Gini impurity).
- The forest averages 300 such trees. Each tree overfits on its own, but averaging decorrelated trees reduces variance.

**Why it is a reasonable candidate.**
- **It handles thresholds natively.** Default risk jumps between `PAY_1 = 1` and `PAY_1 = 2`, rather than rising smoothly. A tree represents that with a single split on `PAY_1 ≥ 2`, with no need to assume a functional form.
- **It captures interactions automatically.** A tree that splits first on `PAY_1` and then on `UTIL_1` can learn the pattern from the Data page ("utilization matters only when the client isn't already badly late") without anyone specifying it.
- **It is robust to this data's messiness.** Correlated bill columns, skewed payments, and ordinal codes with odd values like −2 don't hurt tree splits.
- **It is a step up in flexibility without being a black box.** Permutation importance and partial dependence plots still let us explain what the model learned.

**Configuration.**
- `RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample")`.
- Grid-searched with 5-fold CV AUC over:
  - `max_depth` ∈ {8, 12, None}
  - `min_samples_leaf` ∈ {5, 20, 50}
  - `max_features` ∈ {"sqrt", 0.3}
- **Best: depth 12, min leaf 50, sqrt features.** The search chose the largest leaf size, meaning it preferred heavily regularized trees. The label is noisy enough that small leaves were fitting noise.

## Interpretability Tools

- **Logistic regression:** standardized coefficients.
- **Random forest:** *permutation importance* on the test set. This is the drop in test AUC when one feature's values are shuffled. We chose it over the built-in impurity importance because impurity importance is biased toward high-cardinality numeric features.
- **Partial dependence** of the random forest on (`PAY_1`, `UTIL_1`) jointly, to show the interaction the model learned.
- **Calibration curves** to check whether predicted probabilities can be read literally as default probabilities.

## How Every Number Is Produced (step by step)

Everything below runs in [`src/model.py`](https://github.com/ritheeshkramakrishnan/final-project-2600/blob/main/src/model.py) with `random_state = 42`.

1. **Load** the UCI file (30,000 rows, 23 features + label). No missing values.
2. **Clean** (see [Data](Data)): merge undocumented `EDUCATION` and `MARRIAGE` codes into "other"; signed log of bills; `log(1+x)` of payments and limit.
3. **Engineer** 5 features: `UTIL_1`, `AVG_UTIL`, `PAY_RATIO`, `N_LATE`, `MAX_DELAY`.
4. **Encode** categories: `SEX` → 0/1 `FEMALE`; `EDUCATION`, `MARRIAGE` → one-hot (one level dropped). Result: 31 inputs.
5. **Split** 80/20, stratified: 24,000 train, 6,000 test, both 22.1% default. The test set is not used again until step 9.
6. **Tune** each model with `GridSearchCV`, 5-fold stratified cross-validation, scored by ROC-AUC, on the training set only.
7. **Pick the cutoff**: `cross_val_predict` gives each training client a probability from a model that never saw that client; we take the cutoff that maximizes F1 on those predictions (0.58 LR, 0.56 RF).
8. **Refit** the best configuration on all 24,000 training clients.
9. **Test once** on the 6,000 held-out clients: ROC-AUC, PR-AUC, accuracy, precision, recall, F1 at the chosen cutoff, confusion matrix.
10. **Bootstrap** the test set 1,000 times for a 95% confidence interval on AUC(RF) − AUC(LR); permutation importance for the forest; coefficients for LR.

Every printed number is saved to [`results/metrics.json`](https://github.com/ritheeshkramakrishnan/final-project-2600/blob/main/results/metrics.json).

### What each metric means on this data

- **ROC-AUC 0.778** (forest): pick one defaulter and one non-defaulter at random; 77.8% of the time the forest gives the defaulter the higher score. 0.5 is a coin flip.
- **Recall 0.574**: of the 1,327 test defaulters, the forest flags 761.
- **Precision 0.513**: of the 1,484 clients the forest flags, 761 really default.
- **F1 0.541**: the harmonic mean of precision and recall; used only to choose the cutoff.
- **Why the cutoff is near 0.5 here**: class weighting tells the model a missed defaulter costs about 3.5 times a false alarm (the ratio of non-defaulters to defaulters), which pushes predicted probabilities up. In our earlier run without class weighting, the best cutoffs were 0.27 and 0.30 (see the note on the slides in [Results](Results)).
