# Cross-Asset Generalization Study — Final Report


---

## 1. Executive Summary

This study trained an XGBoost classifier on **SPY** daily data (Jan 2005 – Dec
2018) to predict next-day price direction (up/down), then tested whether the
learned patterns **generalize** to two other U.S. equity ETFs — **QQQ**
(Nasdaq-100) and **IWM** (Russell 2000) — over a fully out-of-sample period
(Jan 2019 – Apr 2025).

**Key finding:** The model does not meaningfully generalize across assets.
All three evaluation sets produced ROC-AUC values between 0.49 and 0.52 —
statistically indistinguishable from a coin flip (AUC = 0.50). Hyperparameter
tuning via Bayesian optimization (80 Optuna trials) and an expanded 32-feature
set failed to push performance beyond the random baseline in any economically
significant way.

---

## 2. Experimental Setup

### 2.1 Data

| Parameter | Value |
|-----------|-------|
| Training asset | SPY (S&P 500 ETF) |
| Training period | 2005-01-01 → 2018-12-31 (3,472 usable rows) |
| Validation split | Last 15% of training window, chronological (521 rows) |
| Test assets | QQQ (Nasdaq-100), IWM (Russell 2000) |
| Test period | 2019-01-01 → 2025-12-31 (1,709 rows each) |
| Data source | Yahoo Finance via `yfinance` |
| Missing values | Forward-fill → back-fill on raw OHLCV; NaN rows dropped post-features |

### 2.2 Features (32 total)

All indicators use only **look-back** windows (no future data leakage).

| Category | Features |
|----------|----------|
| **Momentum / Trend** | RSI, RSI delta, MACD line/signal/histogram/histogram delta, Stochastic %K/%D, Williams %R, momentum (10d/20d), rate of change (10d) |
| **Volatility** | ATR, ATR %, Bollinger Bands (upper/mid/lower/pct), rolling 20-day volatility |
| **Returns** | 1-day, 5-day, 10-day, 20-day returns |
| **Mean Reversion** | Close-to-high-20, close-to-low-20, mean reversion (20d) |
| **Trend Strength** | EMA ratio 5/20, EMA ratio 10/50 |
| **Volume / Misc** | Volume ratio (20d), up-day ratio (10d/20d), overnight gap |

### 2.3 Model & Tuning

| Parameter | Value |
|-----------|-------|
| Model | XGBoost binary classifier (`XGBClassifier`) |
| Tuner | Optuna (TPE sampler), 80 trials, 5-fold chronological CV (`TimeSeriesSplit`) |
| Objective | Maximize mean ROC-AUC over CV folds |
| Random seed | 42 (all components) |

**Best hyperparameters found (trial 73 of 80, CV AUC = 0.5233):**

| Hyperparameter | Value |
|----------------|-------|
| `n_estimators` | 400 |
| `max_depth` | 9 |
| `learning_rate` | 0.0892 |
| `subsample` | 0.912 |
| `colsample_bytree` | 0.956 |
| `min_child_weight` | 6 |
| `gamma` | 2.999 |
| `reg_alpha` | 0.00175 |
| `reg_lambda` | 0.0159 |
| `scale_pos_weight` | 1.835 |

---

## 3. Results

### 3.1 Performance Summary

| Ticker | N | Accuracy | Precision | Recall | F1 | ROC-AUC |
|--------|---|----------|-----------|--------|----|---------|
| **SPY (val)** | 521 | 0.534 | 0.569 | 0.634 | 0.600 | 0.522 |
| **QQQ** | 1,709 | 0.500 | 0.554 | 0.592 | 0.572 | 0.493 |
| **IWM** | 1,709 | 0.532 | 0.536 | 0.770 | 0.632 | 0.511 |

### 3.2 Confusion Matrix Breakdown

**SPY (validation):**
- True Negatives (Down→Down): 96 | False Positives (Down→Up): 138
- False Negatives (Up→Down): 105 | True Positives (Up→Up): 182
- The model has a mild **bullish bias** — predicts "Up" more often than "Down".

**QQQ (out-of-sample):**
- TN: 282 | FP: 461 | FN: 394 | TP: 572
- Strong upward bias — 60.4% of predictions are "Up". The model catches
  up-days (59.2% recall) but at the cost of predicting too many false ups.

**IWM (out-of-sample):**
- TN: 223 | FP: 595 | FN: 205 | TP: 686
- Extreme upward bias — 74.9% of predictions are "Up". High recall (77.0%)
  but very low down-day recall (27.3%). The model essentially defaults to
  predicting "Up" most of the time.

### 3.3 ROC Curves

All three ROC curves hug the diagonal (random classifier line). None of them
show meaningful separation above the 45-degree baseline. QQQ's curve dips
slightly below it (AUC = 0.493), indicating the model is marginally *worse*
than random on that asset.

### 3.4 Feature Importance

The top features by XGBoost gain are surprisingly **flat** — no single feature
dominates:

| Rank | Feature | Gain |
|------|---------|------|
| 1 | `macd_line` | ~7.0 |
| 2 | `ema_ratio_10_50` | ~6.9 |
| 3 | `atr` | ~6.8 |
| 4 | `return_1d` | ~6.8 |
| 5 | `return_10d` | ~6.7 |

All top-15 features have gains between 6.2 and 7.0. This near-uniform
distribution indicates the model is not finding any single strong signal —
it is essentially spreading weight evenly, which is characteristic of
fitting to noise rather than exploiting a genuine pattern.

---

## 4. Analysis & Interpretation

### 4.1 The model does not generalize across assets

The core hypothesis — that technical patterns learned on SPY transfer to QQQ
and IWM — is **not supported**. Performance on the out-of-sample assets is
indistinguishable from random:

- **QQQ (AUC = 0.493):** Actually performs *worse* than a random baseline.
  The Nasdaq-100 has a different sector composition (tech-heavy) and
  volatility profile from the S&P 500, and the model's SPY-trained patterns
  do not transfer.
- **IWM (AUC = 0.511):** A marginal improvement over random, but not
  statistically significant given n=1,709. The Russell 2000's small-cap
  dynamics (higher idiosyncratic risk, less institutional arbitrage) are
  structurally different from SPY.

### 4.2 The model barely works on SPY itself

Even on SPY's own validation set (the most favorable condition), ROC-AUC is
only 0.522. An AUC of 0.50 is a coin flip, so 0.522 represents at best a
faint signal. The 53.4% accuracy, while above 50%, is well within what could
arise from class imbalance or chance over 521 samples.

This suggests that the problem is not just about cross-asset transfer — it is
about the **fundamental difficulty of daily equity direction prediction** using
standard technical indicators.

### 4.3 Hyperparameter tuning provided modest gains

| Metric | Baseline (default params, 14 features) | Tuned (Optuna, 32 features) | Change |
|--------|----------------------------------------|------------------------------|--------|
| SPY accuracy | 0.498 | 0.534 | +3.6 pp |
| SPY AUC | 0.510 | 0.522 | +0.012 |
| IWM accuracy | 0.521 | 0.532 | +1.1 pp |
| IWM AUC | 0.509 | 0.511 | +0.002 |
| QQQ accuracy | 0.506 | 0.500 | −0.6 pp |
| QQQ AUC | 0.511 | 0.493 | −0.018 |

Tuning improved SPY validation slightly but **hurt QQQ performance** — a
classic sign that the optimizer is fitting to noise in the SPY training
distribution, and that "improvement" does not carry to other assets.

### 4.4 Bullish prediction bias

The confusion matrices show the model predicts "Up" far more often than
"Down" across all tickers (especially IWM: 75% of predictions are Up). This
reflects the long-term upward drift in equity markets. The model may be
capturing the base rate (markets go up more often than down) rather than any
genuine daily-level predictive signal.

---

## 5. Lessons Learned

1. **Daily equity direction is approximately efficient.** Standard technical
   indicators (RSI, MACD, Bollinger Bands, etc.) computed on daily bars do
   not contain enough signal to predict next-day direction better than chance.
   This is consistent with the weak-form Efficient Market Hypothesis.

2. **Cross-asset generalization fails for daily direction models.** Even if a
   model had marginal edge on its training asset, that edge does not transfer
   to assets with different sector compositions, volatility regimes, and
   liquidity profiles.

3. **More features and tuning ≠ better generalization.** Expanding from 14 to
   32 features and running 80 Optuna trials improved in-sample metrics
   marginally but degraded out-of-asset performance (QQQ). This is a textbook
   example of optimizing on noise not signal.

4. **Flat feature importance is a red flag.** When no feature meaningfully
   dominates the importance ranking, the model is likely not finding a
   genuine predictive structure — it is distributing weight across noise.

5. **Class imbalance awareness matters.** Markets have a natural upward drift
   (~53-56% of days are "up" days historically). A model that achieves ~53%
   accuracy may simply be exploiting this base rate rather than predicting
   reversals.

---

## 6. What Would Be Needed for This to Work

If one wanted to pursue cross-asset generalization further, the literature
suggests the following (none of which guarantee success):

- **Alternative targets:** Predicting *magnitude* (regression) or multi-day
  returns instead of binary next-day direction.
- **Regime-aware models:** Conditioning on market regimes (VIX levels,
  yield-curve slope, credit spreads) rather than treating all days the same.
- **Higher-frequency data:** Intraday patterns may contain more exploitable
  microstructure signals than daily bars.
- **Fundamental / alternative data:** Sentiment, options flow, earnings
  surprises, macro indicators — features that go beyond price/volume.
- **Domain adaptation techniques:** Explicitly modeling the distribution shift
  between assets rather than assuming identical feature distributions.

---

## 7. Conclusion

The Cross-Asset Generalization Study demonstrates that an XGBoost model
trained on SPY daily technical features from 2005–2018 does **not**
generalize to QQQ or IWM in 2019–2025. All ROC-AUC scores fall within
the 0.49–0.52 range (random baseline = 0.50), and hyperparameter tuning
does not overcome this ceiling. The study provides empirical evidence
supporting market efficiency at the daily frequency for this class of
features and models.

---

*Generated from pipeline outputs in `outputs/`. See `outputs/plots/` for
ROC curves, confusion matrices, and metric comparison charts.*
