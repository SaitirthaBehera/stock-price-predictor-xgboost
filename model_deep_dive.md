# 📚 Complete Deep-Dive: Your Stock Price Predictor Model

> A thorough, phase-by-phase breakdown of every concept used in the project.
> Read this top to bottom. Do not skip phases.

---

## 🗺️ Overview of All Phases

| Phase | Topic |
|---|---|
| **Phase 1** | The Raw Data — OHLCV |
| **Phase 2** | Feature Engineering — Technical Indicators |
| **Phase 3** | The Target Variable |
| **Phase 4** | Data Preprocessing — Scaling |
| **Phase 5** | Train/Test Split |
| **Phase 6** | XGBoost — How It Works |
| **Phase 7** | Model Training |
| **Phase 8** | Predictions |
| **Phase 9** | Evaluation — MAE & Directional Accuracy |
| **Phase 10** | Feature Importance |
| **Phase 11** | BUY/SELL Signal Logic |

---

## Phase 1: The Raw Data — OHLCV

### What is it?
Every single trading day, a stock has exactly 5 raw data points:

| Column | Full Name | What it means |
|---|---|---|
| **O** | Open | The price when the market opened that morning |
| **H** | High | The highest price the stock touched that day |
| **L** | Low | The lowest price the stock touched that day |
| **C** | Close | The price when the market closed that evening |
| **V** | Volume | How many shares were bought/sold that day |

### Why do we use it?
These 5 values are the **ground truth** of what happened to a stock each day.
Every technical indicator ever invented is derived from some combination of these 5 values.

### How do we get it?
```python
import yfinance as yf
df = yf.download("RELIANCE.NS", period="10y", interval="1d")
```
- `yfinance` is a Python library that fetches this data free from **Yahoo Finance**.
- `period="10y"` means 10 years of historical data (~2,400 rows for daily data).
- `interval="1d"` means one row per trading day.

### Where is it used?
- Directly as features: `Open`, `High`, `Low`, `Volume`
- As the base for calculating every indicator: `Close` is used to calculate MA, RSI, MACD, and Bollinger Bands.

---

## Phase 2: Feature Engineering — Technical Indicators

> **Feature Engineering** means creating new, smarter columns from your raw data.
> Raw OHLCV data alone is not very predictive. Indicators summarize patterns.

### 2.1 — Moving Average 7 (MA7) and Moving Average 21 (MA21)

#### What is it?
A **Moving Average** takes the average closing price over the last N days.
- **MA7** = Average of the last 7 days of closing prices
- **MA21** = Average of the last 21 days of closing prices

#### Why use it?
Stock prices are noisy and jump up/down daily. Moving averages **smooth out the noise** and show the underlying trend direction.
- If today's price is ABOVE MA21, the stock is in an **uptrend**.
- If today's price is BELOW MA21, the stock is in a **downtrend**.

#### How is it calculated?
```python
df['MA7'] = df['Close'].rolling(7).mean()
df['MA21'] = df['Close'].rolling(21).mean()
```
- `.rolling(7)` creates a sliding window of 7 days.
- `.mean()` takes the average of those 7 days.

#### Why MA7 and MA21 specifically?
- **MA7** captures **short-term** momentum (1.5 weeks).
- **MA21** captures **medium-term** momentum (~1 month).
- They are among the most widely used by professional traders.
- Your feature importance chart confirmed MA21 was the most powerful feature (~32%).

---

### 2.2 — RSI (Relative Strength Index)

#### What is it?
RSI is a **momentum oscillator** that measures the speed and magnitude of price changes. It outputs a value between **0 and 100**.
- RSI > 70 → Stock is **overbought** (might fall soon)
- RSI < 30 → Stock is **oversold** (might rise soon)
- RSI ~ 50 → Neutral

#### Why use it?
RSI helps identify when a stock has moved too far, too fast in one direction — signaling a possible reversal.

#### How is it calculated?
```python
delta = df['Close'].diff()              # Day-to-day change in price
gain = delta.clip(lower=0).rolling(14).mean()   # Avg of UP days (14-day)
loss = -delta.clip(upper=0).rolling(14).mean()  # Avg of DOWN days (14-day)
rs = gain / loss                        # Relative Strength ratio
df['RSI'] = 100 - (100 / (1 + rs))     # RSI formula
```
- `.diff()` gives you how much the price changed from yesterday.
- `.clip(lower=0)` keeps only positive changes (gains).
- `.clip(upper=0)` keeps only negative changes (losses), then we negate it.
- 14 days is the **standard RSI period** used industry-wide.

#### Where does it appear in your model?
RSI showed near-zero feature importance. This is because on trend-following stocks like Reliance, the price rarely goes overbought/oversold enough for RSI to add information beyond what MA21 already captures.

---

### 2.3 — MACD (Moving Average Convergence Divergence)

#### What is it?
MACD is a **trend-following momentum indicator** that shows the relationship between two different moving averages.

It has 3 components:
| Component | Formula | What it tells you |
|---|---|---|
| **MACD Line** | EMA(12) - EMA(26) | Short-term vs long-term trend gap |
| **Signal Line** | EMA(9) of MACD | Smoothed version of the MACD |
| **MACD Histogram** | MACD - Signal Line | Momentum direction and strength |

#### What is EMA?
**EMA = Exponential Moving Average.** Unlike a simple MA (which weights all days equally), EMA gives **more weight to recent days**, making it more responsive to new price changes.

#### Why use MACD?
- When **MACD crosses above Signal Line** → Bullish signal (buy)
- When **MACD crosses below Signal Line** → Bearish signal (sell)
- The Histogram shows whether momentum is accelerating or decelerating.

#### How is it calculated?
```python
ema12 = df['Close'].ewm(span=12, adjust=False).mean()  # 12-day EMA
ema26 = df['Close'].ewm(span=26, adjust=False).mean()  # 26-day EMA
df['MACD'] = ema12 - ema26
df['Signal_Line'] = df['MACD'].ewm(span=9, adjust=False).mean()
df['MACD_Hist'] = df['MACD'] - df['Signal_Line']
```
- `.ewm(span=12)` calculates the Exponential Weighted Moving Average with span=12.
- Standard industry settings: 12, 26, 9 (used by millions of traders worldwide).

---

### 2.4 — Bollinger Bands

#### What is it?
Bollinger Bands draw an **envelope** around the price using a moving average and standard deviation. They consist of:
| Band | Formula | Meaning |
|---|---|---|
| **Middle Band (MB)** | 20-day MA of Close | The trend center |
| **Upper Band (UB)** | MB + (2 × STD) | Upper price boundary |
| **Lower Band (LB)** | MB - (2 × STD) | Lower price boundary |
| **BB_Width** | UB - LB | How wide the bands are (volatility measure) |
| **BB_Position** | (Close - LB) / (UB - LB) | Where is price within the bands (0=bottom, 1=top) |

#### Why use it?
- **Wide bands** = high volatility period
- **Narrow bands** = low volatility (often precedes a big move)
- **BB_Position near 1** = price is at the top of its range (potentially overbought)
- **BB_Position near 0** = price is at the bottom (potentially oversold)

#### How is it calculated?
```python
df['MB'] = df['Close'].rolling(20).mean()
df['STD'] = df['Close'].rolling(20).std()
df['UB'] = df['MB'] + (2 * df['STD'])
df['LB'] = df['MB'] - (2 * df['STD'])
df['BB_Width'] = df['UB'] - df['LB']
df['BB_Position'] = (df['Close'] - df['LB']) / (df['UB'] - df['LB'])
```

#### Why 2 standard deviations?
Statistically, ~95% of all price values fall within 2 standard deviations of the mean. So prices touching the outer bands is statistically rare and significant.

---

## Phase 3: The Target Variable

#### What is it?
The **target** is what the model is trying to predict — the answer.

```python
df['Target'] = df['Close'].shift(-1)
```

`.shift(-1)` shifts the Close column UP by 1 row. So for each row (today), the Target column contains **tomorrow's closing price**.

#### Why shift(-1) and not something else?
We want to predict the **next day's price**. By shifting Close by -1, we align today's features with tomorrow's price in the same row. This is the standard approach for next-day prediction.

#### Why did we exclude `Close` from features?
Because `Close` today is almost identical to `Target` (tomorrow's Close). If we included it, the model would just learn "tomorrow ≈ today" — a trivial pattern that gives artificially high accuracy but no real predictive power. This is called **data leakage**.

---

## Phase 4: Data Preprocessing — Scaling

#### What is it?
Scaling transforms all feature values into a **common range** (0 to 1) using MinMaxScaler.

```python
from sklearn.preprocessing import MinMaxScaler
scaler_X = MinMaxScaler()
X_scaled = scaler_X.fit_transform(X)
```

#### Why do we scale?
Different features have very different magnitudes:
- `Volume` can be 10,000,000+
- `RSI` is always between 0–100
- `MACD` might be 5–50

Without scaling, Volume would dominate the model simply because its numbers are bigger — not because it is more important. Scaling puts everything on equal footing.

#### Why MinMaxScaler specifically?
MinMaxScaler maps values to [0, 1]:
$$X_{scaled} = \frac{X - X_{min}}{X_{max} - X_{min}}$$

It preserves the shape of the original distribution and works well with tree-based models like XGBoost.

#### Why didn't we scale `y` (target)?
We scale features (X) so the model can compare them fairly. The target (y) is the actual rupee price — we want predictions in real rupees, not scaled values. So y_scaled = y (unchanged).

---

## Phase 5: Train/Test Split

#### What is it?
We divide our data into two parts:
- **Training set (80%):** The model learns from this data.
- **Test set (20%):** We evaluate how well the model predicts data it has NEVER seen.

```python
split = int(len(X_scaled) * 0.8)
X_train, X_test = X_scaled[:split], X_scaled[split:]
y_train, y_test = y_scaled[:split], y_scaled[split:]
```

#### Why 80/20?
It is the most common industry standard split. 80% gives enough data to learn patterns. 20% gives enough data to evaluate performance reliably.

#### Why NO shuffle?
This is critical for time-series data. If you shuffled and split randomly:
- A row from 2024 might end up in the training set.
- A row from 2020 might end up in the test set.
- The model would have "seen the future" during training.

By keeping the data in chronological order (first 80% = older data for training, last 20% = newer data for testing), we simulate how the model would actually perform in the real world — where you always train on the past and predict the future.

---

## Phase 6: XGBoost — How It Works

### 6.1 — What is XGBoost?
**XGBoost = Extreme Gradient Boosting.**
It is a machine learning algorithm that builds an ensemble (collection) of **Decision Trees**, where each new tree corrects the mistakes of the previous ones.

### 6.2 — What is a Decision Tree?
A Decision Tree splits data into branches based on conditions. For example:
```
Is MA21 > 1400?
├── YES → Is Open > 1380? → Predict ₹1420
└── NO  → Is RSI < 40?   → Predict ₹1290
```
Each path from root to leaf gives a prediction.

**Key limitation of a single Decision Tree:**
It can overfit (memorize training data perfectly but fail on new data) and cannot extrapolate outside its training range.

### 6.3 — What is Gradient Boosting?
Instead of building one big tree, boosting builds **many small trees sequentially:**
1. Tree 1 makes predictions → has errors
2. Tree 2 learns to correct Tree 1's errors
3. Tree 3 learns to correct Tree 2's residual errors
4. ... repeat for n_estimators trees
5. Final prediction = sum of all trees' predictions

This is called **gradient descent in function space** — each tree takes a step in the direction that reduces the overall error.

### 6.4 — Your XGBoost Hyperparameters Explained

```python
model = XGBRegressor(
    n_estimators=1000,      # Build 1000 trees
    learning_rate=0.01,     # Each tree contributes only 1% to the final answer
    max_depth=4,            # Each tree can have at most 4 levels of splits
    subsample=0.7,          # Each tree uses a random 70% of training rows
    colsample_bytree=0.7,   # Each tree uses a random 70% of features
    min_child_weight=5,     # A leaf node must have at least 5 data points
    gamma=0.1,              # Minimum loss reduction required to make a split
    reg_alpha=0.1,          # L1 regularization (sparsity penalty)
    reg_lambda=1.0,         # L2 regularization (weight magnitude penalty)
    random_state=42,        # Reproducibility seed
    verbosity=0             # Silent mode (no training output spam)
)
```

| Hyperparameter | Purpose | Analogy |
|---|---|---|
| `n_estimators=1000` | More trees = more chances to learn | More students solving the same problem |
| `learning_rate=0.01` | Slow, careful steps prevent overfit | Taking small steps to not overshoot the answer |
| `max_depth=4` | Shallow trees avoid memorizing noise | Don't go too deep into rabbit holes |
| `subsample=0.7` | Random row sampling adds diversity | Each tree sees a different 70% perspective |
| `colsample_bytree=0.7` | Random feature sampling adds diversity | Each tree focuses on different indicators |
| `min_child_weight=5` | Prevents splitting on tiny groups | Need at least 5 examples to make a rule |
| `gamma=0.1` | Only split if it significantly reduces error | Don't split unless it's worth it |
| `reg_alpha/lambda` | Penalty for complexity (regularization) | Keep the model simple to generalize better |

---

## Phase 7: Model Training

```python
model.fit(
    X_train, y_train.ravel(),
    eval_set=[(X_test, y_test.ravel())],
    verbose=False
)
```

#### What happens during `.fit()`?
1. XGBoost starts with a simple prediction (mean of all target values).
2. It calculates the error (residuals) of that prediction.
3. It builds Tree 1 to fit those residuals.
4. It updates predictions: new_pred = old_pred + (learning_rate × Tree1_output).
5. Calculates new residuals → builds Tree 2 → repeat.
6. After 1000 trees, training is complete.

#### What is `eval_set`?
It passes the test set to the model during training so it can monitor test performance at each tree. This is used with early stopping (though you didn't use early stopping, it is good practice).

#### What is `.ravel()`?
It flattens a 2D array into 1D. For example:
- Before: `[[1400], [1350], [1420]]` — shape (3, 1)
- After: `[1400, 1350, 1420]` — shape (3,)

XGBoost requires 1D target arrays, so `.ravel()` converts it.

---

## Phase 8: Predictions

```python
y_pred = model.predict(X_test).reshape(-1, 1)
y_actual = y_test.reshape(-1, 1)
```

#### What happens during `.predict()`?
The test data flows through all 1000 trees. Each tree votes with its prediction, and the final output is the **sum of all trees' contributions** (scaled by learning_rate).

#### What is `.reshape(-1, 1)`?
It reshapes the 1D prediction array back into a 2D column vector so it matches the shape of y_actual for comparison.

---

## Phase 9: Evaluation

### 9.1 — MAE (Mean Absolute Error)
```python
from sklearn.metrics import mean_absolute_error
mae = mean_absolute_error(y_actual, y_pred)
print(f"Mean Absolute Error: ₹{mae:.2f}")
```

#### What is MAE?
$$MAE = \frac{1}{n} \sum_{i=1}^{n} |y_{actual} - y_{predicted}|$$

It is the **average of how wrong the model is in rupees.**
Your MAE of ₹17.20 means the model is off by ₹17.20 on average per day.

#### Is ₹17.20 good?
Reliance trades around ₹1200–₹1500. So ₹17.20 error ≈ **~1.2% error**. That is quite good for stock prediction.

---

### 9.2 — Directional Accuracy

```python
actual_direction = np.sign(df['Close'].values[split+1:] - df['Close'].values[split:-1])
predicted_direction = np.sign(y_pred[1:].ravel() - df['Close'].values[split:-1])
directional_accuracy = np.mean(actual_direction == predicted_direction) * 100
baseline_accuracy = np.mean(actual_direction == 1) * 100
```

#### What is Directional Accuracy?
Instead of measuring HOW WRONG the price prediction is, it measures: **Did we correctly predict if the price went UP or DOWN?**

`np.sign()` converts any number to:
- `+1` if positive (price went UP)
- `-1` if negative (price went DOWN)
- `0` if zero (no change)

#### What is the Baseline?
The baseline is what a completely dumb strategy achieves: **"Always predict the market goes UP."** If this achieves 49%, the market went up 49% of days during your test period. Your model at ~70% is dramatically better.

#### Why is directional accuracy more useful than MAE for trading?
Because you don't need the exact price. You just need to know: **Buy today or not?** Even if your predicted price is ₹1410 and actual is ₹1425, if both are higher than today's ₹1400, your BUY signal was still correct.

---

## Phase 10: Feature Importance

```python
feat_imp = model.feature_importances_
```

#### What is Feature Importance in XGBoost?
After training 1000 trees, XGBoost tracks **how often each feature was used to make a split** and **how much each split reduced the error.** Features used frequently for high-impact splits get high importance scores.

#### Your results:
| Feature | Importance | Why |
|---|---|---|
| MA21 | ~32% | Captures the dominant trend; price closely follows its 21-day average |
| Open | ~26% | Opening price is a strong predictor of closing price same day |
| MA7 | ~17% | Short-term trend momentum |
| Low/High | ~14/11% | Daily range gives context for price direction |
| RSI/MACD/BB/Volume | ~0% | Overshadowed by pure price-level features on trending stocks |

#### Why does MA21 dominate?
On institutional, trend-following stocks like Reliance, the price moves in smooth, sustained trends. The 21-day average closely tracks the price trajectory. The model learns that knowing "where is price relative to its recent trend" is the most powerful signal.

---

## Phase 11: BUY/SELL Signal Logic

```python
current_price = df['Close'].iloc[-1]
tomorrow_price = next_price[0]
change = tomorrow_price - current_price
change_pct = (change / current_price) * 100

if change_pct > 1:
    print("Signal: Strong Buy")
elif change_pct > 0:
    print("Signal: Mild Buy")
elif change_pct > -1:
    print("Signal: Mild Sell")
else:
    print("Signal: Strong Sell")
```

#### What is happening?
1. We take the **last row** of your data (the most recent trading day) as input.
2. Feed it through the trained model to predict **tomorrow's closing price**.
3. Calculate the **% change** from today's close to tomorrow's predicted close.
4. Map that % change to a human-readable trading signal.

#### Why 1% and -1% as thresholds?
- Changes under 1% are within normal daily noise/spread.
- A predicted change > 1% is a statistically meaningful upward move.
- These thresholds can be tuned based on your risk appetite.

---

## 🎓 Final Summary

| Concept | What it does in your model |
|---|---|
| OHLCV Data | Raw material — the ground truth of price action |
| MA7 / MA21 | Smooth out noise; show short and medium-term trend |
| RSI | Measures overbought/oversold momentum |
| MACD | Measures trend convergence/divergence |
| Bollinger Bands | Measures volatility and relative price position |
| Target (shift -1) | Aligns today's features with tomorrow's price |
| MinMaxScaler | Normalizes features to equal scale |
| 80/20 Chronological Split | Simulates real-world train-on-past, predict-future |
| XGBoost | Ensemble of 1000 corrective decision trees |
| Hyperparameters | Control speed, depth, and regularization of learning |
| MAE | How many rupees off the prediction is on average |
| Directional Accuracy | Did we get the UP/DOWN direction right? |
| Feature Importance | Which indicators actually drove the predictions |
| BUY/SELL Signal | Translates price prediction into actionable trade signal |
