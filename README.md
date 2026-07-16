# 📈 Multi-Cap Stock Price Predictor (XGBoost)

A machine learning project that predicts the **next-day closing price and direction** of Indian equities across various market capitalizations (Large, Mid, and Small-Caps) using technical indicators and an XGBoost Regressor, trained on 10 years of historical data.

> ⚠️ This model is designed for trend-following equities. While it generalizes well across all market capitalizations (showing the highest outperformance in Small-Caps), it struggles with news-sensitive sectors (such as Banking) or stocks undergoing extreme, sudden price spikes/crashes.

---

## 🔍 How It Works

1. Downloads 10 years of historical OHLCV data using `yfinance` (processed in-memory, no local CSV output).
2. Engineers technical indicators as features.
3. Trains an XGBoost Regressor to predict the next-day closing price.
4. Evaluates absolute price errors (MAE) and directional accuracy (Up/Down).
5. Outputs a BUY / SELL signal based on predicted price change.

---

## 📊 Features Used

| Feature | Description |
|---|---|
| Open, High, Low, Volume | Raw OHLCV data |
| MA7, MA21 | 7-day and 21-day Moving Averages |
| RSI | Relative Strength Index (14-day) |
| MACD, Signal Line, MACD Histogram | Momentum indicators |
| BB_Width, BB_Position | Bollinger Band width and position |

> `Close` was intentionally excluded from features to avoid data leakage.

---

## 🤖 Model

**XGBoost Regressor** with the following key hyperparameters:

| Parameter | Value |
|---|---|
| n_estimators | 1000 |
| learning_rate | 0.01 |
| max_depth | 4 |
| min_child_weight | 5 |
| gamma | 0.1 |
| colsample_bytree | 0.7 |
| subsample | 0.7 |

---

## 📊 Feature Importance Findings

| Feature | Importance |
|---|---|
| MA21 | ~32% |
| Open | ~26% |
| MA7 | ~17% |
| Low | ~14% |
| High | ~11% |
| MACD, RSI, BB, Volume | ~0% |

**Key Insight:** Stable large-caps follow strong trend-based patterns—moving averages dominate. Momentum indicators (RSI, MACD) contributed almost nothing to the tree splits.

---

## 🧪 Batch Generalization Test (10-Year Data Benchmark)

To rigorously evaluate the model's performance, the entire pipeline was run back-to-back in an automated benchmark across **90 different stocks** (30 Large-Caps, 30 Mid-Caps, and 30 Small-Caps from Nifty indices) using 10 years of historical data.

Directional accuracy (predicting if the next-day price goes Up or Down) was compared against a baseline strategy of always guessing "Up".

| Category | Avg Model Accuracy | Avg Baseline (Always Up) | Net Outperformance |
| :--- | :---: | :---: | :---: |
| **Large-Cap** | 60.94% | 48.99% | **+11.95%** |
| **Mid-Cap** | 62.10% | 49.05% | **+13.05%** |
| **Small-Cap** | 64.32% | 46.84% | **+17.48%** |

### 🔍 Major Takeaways:
1. **Universal Edge:** The model shows a clear, statistically significant edge over the baseline across all market caps, beating the baseline by **11% to 17%** on average.
2. **Small-Cap Momentum Advantage:** The model performed best on **Small-Caps (+17.48% outperformance)**. Small-caps tend to lock into strong, continuous trends once they break out, which matches the model's high reliance on moving averages.
3. **Robust Portfolio Showcase:** This automated multi-stock test validates that the model extracts genuine market signals across different market capitalization levels and trading environments.

---

## 🚦 BUY / SELL Signal Logic

| Condition | Signal |
|---|---|
| change > +1% | Strong Buy |
| change > 0% | Mild Buy |
| change > -1% | Mild Sell |
| change < -1% | Strong Sell |

---

## ⚠️ Limitations

- **XGBoost Extrapolation Limit:** Tree-based models cannot predict values outside the range of their training data. When a stock experiences a sudden, unprecedented exponential run or drop (like `ADANIPOWER` surging 5x–10x in a short period), the model cannot extrapolate to these new price levels.
- **Lag in High Volatility:** The model relies heavily on trend-following indicators like `MA21`. In highly volatile or news-driven stocks, the price frequently detaches from its moving averages, rendering trend indicators ineffective.
- **No Sentiment Analysis:** News, earnings, and macro events are not captured by technical indicators.
- **Past ≠ Future:** Performance on unseen future data may vary.
- **Not Financial Advice:** This is an educational project. Do NOT use this for actual trading decisions.

---

## 🚀 How to Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
2. Open `stock_model.ipynb` in Jupyter or VS Code.
3. Run all cells top to buttom (data is fetched live from Yahoo Finance)

## 🛠️ Tech Stack

- Python, Jupyter Notebook
- `yfinance` — live data download
- `pandas`, `numpy` — data processing
- `scikit-learn` — preprocessing & metrics
- `xgboost` — model
- `matplotlib` — visualization

---

## 🔗 Related Projects

- [Stock Direction Predictor (LSTM)](https://github.com/SaitirthaBehera/stock-direction-predictor) — predicts direction (up/down) using deep learning