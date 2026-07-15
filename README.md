# 📈 Large-Cap Stock Price Predictor (XGBoost)

A machine learning project that predicts the **next-day closing price and direction** of high-cap Indian stocks using technical indicators and an XGBoost Regressor, trained on 10 years of historical data.

> ⚠️ This model is designed for stable, institutional, trend-following Large-Cap stocks. It does NOT generalize well to highly volatile mid/small-caps or news-sensitive banking stocks.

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

## 🧪 Multi-Stock Generalization Test (10-Year Data)

To test the model's performance, the notebook was run across several Indian equities using 10 years of data. Directional accuracy (predicting if the price goes Up or Down) was evaluated against a baseline strategy of always guessing "Up".

| Ticker | Sector / Cap | Model Accuracy | Baseline (Always Up) | Net Outperformance |
| :--- | :--- | :---: | :---: | :---: |
| **HINDUNILVR.NS** | FMCG / Large-Cap | **77.16%** | 47.12% | **+30.04%** |
| **RELIANCE.NS** | Conglomerate / Large-Cap | **70.37%** | 48.97% | **+21.40%** |
| **INFY.NS** | IT / Large-Cap | **68.87%** | 48.56% | **+20.31%** |
| **TCS.NS** | IT / Large-Cap | **68.30%** | 44.65% | **+23.65%** |
| **ITC.NS** | FMCG / Large-Cap | **63.79%** | 45.68% | **+18.11%** |
| **HDFCBANK.NS** | Banking / Large-Cap | **57.30%** | 48.53% | **+8.77%** |
| **ADANIPOWER.NS** | Power / Mid-Cap | **54.94%** | 43.21% | **+11.73%** |
| **SBIN.NS** | Banking / Large-Cap | **53.50%** | 51.44% | **+2.06%** |

### 🔍 Major Takeaways:
1. **FMCG & IT Dominate:** The model achieves stellar results on FMCG (HUL: ~77%) and IT (Infosys/TCS: ~68%). These stocks exhibit smooth, institutional-driven trends that align perfectly with the model's reliance on Moving Averages.
2. **Volatility & Sector Limitations:** The model's performance drops on banking stocks (SBI: ~53.5%) and mid-caps like Adani Power (~54.9%). These assets are highly sensitive to macro news, policy shocks, and sentiment spikes, which technical indicators alone cannot predict.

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

- **Stock-specific Patterns:** Does not generalize well to volatile mid/small caps or news-sensitive banking stocks.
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

- [Stock Direction Predictor (LSTM)](https://github.com/SaitirthaBehera/stock-direction-predictor) — predicts direction (up/down) using deep learning.