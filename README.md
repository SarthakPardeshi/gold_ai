<div align="center">

# 🪙 GoldAI — Intelligent Gold Price Predictor

**An end-to-end Deep Learning web application that forecasts next-day Indian Gold Prices (INR / 10g) using a multi-variate LSTM neural network.**

[![Python](https://img.shields.io/badge/Python-3.10.14-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-CPU-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Flask](https://img.shields.io/badge/Flask-3.0.3-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-MinMaxScaler-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Chart.js](https://img.shields.io/badge/Chart.js-Interactive_UI-FF6384?style=for-the-badge&logo=chartdotjs&logoColor=white)](https://www.chartjs.org/)

</div>

---

## 📖 Overview

**GoldAI** combines time-series deep learning with a modern, dark-gold glassmorphic web dashboard to predict the next trading day's gold price in **Indian Rupees (₹ per 10g)**.

By analyzing a **60-day sliding window** across **7 engineered market and technical indicators**, the stacked **LSTM (Long Short-Term Memory)** model captures non-stationary price momentum, currency exchange effects (`USD/INR`), volatility, and overbought/oversold signals.

### ✨ Key Highlights
- **Live Market Data Integration:** One-click live data fetching from Yahoo Finance (`GC=F` Gold Futures & `INR=X` USD/INR exchange rate) via `yfinance`.
- **Smart CSV Pipeline:** Drag-and-drop either pre-engineered 7-column datasets (`latest_engineered_gold.csv`) or raw pricing CSVs (`gold_data.csv`)—client-side JavaScript (`PapaParse`) automatically computes technical indicators on the fly.
- **Interactive Demo Mode:** Test the full neural network pipeline instantly with synthetically generated 110-day market sequences.
- **Real-Time Visualization:** Interactive `Chart.js` trend graph plotting the 60-day historical price (converted to ₹ / 10g) seamlessly connected to the next-day AI forecast.
- **RAM-Optimized Deployment:** Built with `tensorflow-cpu`, `compile=False` model loading, and explicit garbage collection (`gc.collect()`) for reliable hosting on memory-constrained environments like Render.

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    A["Data Source<br/>(Yahoo Finance / CSV / Demo)"] --> B["Feature Engineering<br/>(7 Technical Indicators)"]
    B --> C["60-Day Sliding Window<br/>Shape: (60, 7)"]
    C --> D["Feature Scaling<br/>(f_scaler.pkl)"]
    D --> E["Stacked LSTM Model<br/>(gold_model.h5)"]
    E --> F["Inverse Scaling<br/>(t_scaler.pkl)"]
    F --> G["Next-Day Price (₹ / 10g)<br/>+ Chart.js Dashboard"]
```

### 🧠 Neural Network Architecture (`gold_model.h5`)

Trained in `gold_ai (1).ipynb` using Adam optimizer and Mean Squared Error (`mse`) loss for 30 epochs (`batch_size=32`):

| Layer | Type | Configuration | Purpose |
| :--- | :--- | :--- | :--- |
| **1** | `LSTM` | `100` units, `return_sequences=True` | Captures sequential temporal dependencies |
| **2** | `Dropout` | `0.3` | Prevents overfitting on market noise |
| **3** | `LSTM` | `100` units, `return_sequences=False` | Condenses sequence into final state vector |
| **4** | `Dropout` | `0.3` | Regularization |
| **5** | `Dense` | `50` units, `activation='relu'` | Non-linear feature projection |
| **6** | `Dense` | `1` unit | Outputs scaled next-day gold price |

### 📊 Engineered Input Features (7)

Every prediction consumes a `(1, 60, 7)` tensor built from the following features:

| # | Feature | Description |
| :-: | :--- | :--- |
| **1** | `Gold_Price_USD` | International gold futures closing price (`GC=F`, USD/oz) |
| **2** | `USD_INR` | USD to INR exchange rate (`INR=X`) |
| **3** | `MA10` | 10-day Simple Moving Average of `Gold_Price_INR` |
| **4** | `MA50` | 50-day Simple Moving Average of `Gold_Price_INR` |
| **5** | `EMA10` | 10-day Exponential Moving Average of `Gold_Price_INR` |
| **6** | `Volatility` | 10-day rolling standard deviation of `Gold_Price_INR` |
| **7** | `RSI` | 14-period Relative Strength Index |

---

## 📁 Project Structure

```text
gold_price_ai/
├── app.py                        # Flask backend, RAM-optimized model loader & API routes
├── fetch_data.py                 # Standalone Yahoo Finance scraper & feature engineering script
├── predict_test.py               # CLI script to verify inference on latest_engineered_gold.csv
├── check_scalers.py              # Utility to inspect MinMaxScaler data bounds
├── try_load.py                   # Diagnostic script for testing Keras model loading
├── gold_model.h5                 # Pre-trained Keras LSTM model weights
├── f_scaler.pkl                  # Fitted Scikit-learn MinMaxScaler for 7 input features
├── t_scaler.pkl                  # Fitted Scikit-learn MinMaxScaler for target INR price
├── gold_data.csv                 # Raw historical gold market dataset
├── latest_engineered_gold.csv    # Pre-engineered 7-feature dataset
├── gold_ai.ipynb                 # Initial model exploration notebook
├── gold_ai (1).ipynb             # Full training, scaling & evaluation notebook
├── requirements.txt              # Python dependencies
├── runtime.txt                   # Python runtime specification (python-3.10.14)
├── templates/
│   └── index.html                # Main dashboard UI & About/Documentation modals
└── static/
    ├── style.css                 # Dark-gold glassmorphic styling & animations
    ├── script.js                 # CSV parsing, JS feature engineering, API calls & Chart.js
    └── aurora.js                 # Background visual effects
```

---

## 🚀 Getting Started

### Prerequisites
- **Python 3.10.x** (recommended, matches `runtime.txt`)
- `pip` package manager

### 1. Clone the Repository
```bash
git clone https://github.com/SarthakPardeshi/gold_ai.git
cd gold_ai
```

### 2. Create a Virtual Environment & Install Dependencies
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Run the Application
```bash
python app.py
```
The server will start on **`http://localhost:5000`** (or the port specified by the `PORT` environment variable).

### 4. Production Deployment (Gunicorn / Render)
```bash
gunicorn app:app
```

---

## 🧪 Utility Scripts

| Script | Command | Description |
| :--- | :--- | :--- |
| **Fetch & Engineer Data** | `python fetch_data.py` | Downloads `GC=F` and `INR=X` since `2010-01-01`, computes the 7 features, and saves `latest_engineered_gold.csv`. |
| **Test CLI Prediction** | `python predict_test.py` | Loads the last 60 rows of `latest_engineered_gold.csv` and prints the predicted next-day INR price. |
| **Inspect Scalers** | `python check_scalers.py` | Prints `data_max_` values stored in `f_scaler.pkl` and `t_scaler.pkl`. |
| **Verify Model Load** | `python try_load.py` | Tests loading `gold_model.h5` and logs any traceback to `err.txt`. |

---

## 🔌 API Reference

### `GET /`
Renders the main GoldAI web dashboard (`templates/index.html`).

### `GET /fetch_live`
Downloads the past 1 year of `GC=F` and `INR=X` data from Yahoo Finance, computes the 7 technical indicators, and returns the most recent 60-day window.

**Response (`200 OK`):**
```json
{
  "status": "success",
  "features": [[...], ...],
  "dates": ["2026-01-01", "..."]
}
```

### `POST /predict`
Runs LSTM inference on a `60 × 7` feature matrix.

**Request Body:**
```json
{
  "features": [
    [2050.5, 83.5, 171200.0, 169800.0, 171050.0, 950.2, 58.4]
  ]
}
```

**Response (`200 OK`):**
```json
{
  "status": "success",
  "predicted_gold_price_inr": 74850.25
}
```

> **Note:** If the model is still initializing in memory, endpoints return `503 Service Unavailable` with `{ "status": "loading", "message": "AI Model is warming up... wait 30s." }`.

---

## ⚠️ Disclaimer

This project is built for **educational and research purposes only**. Financial markets are inherently volatile, and predictions generated by machine learning models should **not** be considered financial or investment advice.

---

## 👨‍💻 Author

**Sarthak Pardeshi (Richie)**  
- GitHub: [@SarthakPardeshi](https://github.com/SarthakPardeshi)
