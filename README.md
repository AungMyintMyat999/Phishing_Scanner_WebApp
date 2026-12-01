# PhishGuard — Real-Time Phishing URL Scanner

A lightweight, real-time phishing URL detection web application built with **Flask**, **scikit-learn**, and a dark/slate cybersecurity dashboard. It analyzes lexical URL structure in milliseconds without ever fetching or visiting the target URL.

## Live Preview

![PhishGuard Dashboard](dashboard.png)

![PhishGuard Dashboard Preview](dashboard1.png)

## Features

- **Machine Learning Detection**: Trains a `RandomForestClassifier` on the 10,000-row [Phishing Website Detection dataset](https://raw.githubusercontent.com/shreyagopal/Phishing-Website-Detection-by-Machine-Learning-Techniques/master/DataFiles/5.urldata.csv) (`5.urldata.csv`) using 7 lexical URL features:
  - `Have_IP` — Detects raw IPv4, IPv6, decimal, or hex IP addresses in the host.
  - `Have_At` — Detects `@` credential/spoofing tokens in the URL.
  - `URL_Length` — Flags URLs at or above the 54-character threshold.
  - `URL_Depth` — Counts nested path segments.
  - `Redirection` — Detects `//` redirection tokens after the protocol scheme.
  - `Prefix/Suffix` — Flags hyphenated (`-`) domain names.
  - `TinyURL` — Detects known URL-shortening domains (e.g., `bit.ly`, `tinyurl.com`, `t.co`).
- **Real-Time REST API (`/scan`)**: Accepts any URL string and returns the predicted class (`Legitimate` or `Phishing`), risk probability percentage, triggered risk signals, and full 7-feature breakdown.
- **Cybersecurity Dashboard**: Minimalist dark/slate UI with teal/blue accents, animated Risk Score gauge, triggered signal alerts, feature breakdown cards, quick test samples, and recent scan history.

## Project Structure

```text
Phishing_Scanner_WebApp/
├── app.py                  # Flask backend with /, /health, and /scan endpoints
├── feature_extractor.py    # Real-time lexical feature extractor (7 features)
├── train_model.py          # Dataset fetcher and Random Forest training script
├── phishing_model.pkl      # Saved trained Random Forest classifier
├── model_metadata.json     # Model accuracy, ROC-AUC, and feature importances
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation
└── templates/
    └── index.html          # Dark/slate cybersecurity scanner dashboard
```

## Quick Start

### 1. Create a virtual environment and install dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Train the Random Forest model

```powershell
python train_model.py
```

This downloads `5.urldata.csv`, evaluates the Random Forest classifier on a stratified 80/20 split, and writes `phishing_model.pkl` and `model_metadata.json`.

### 3. Run the Flask web server

```powershell
python app.py
```

Open **http://127.0.0.1:5000** in your browser to use the dashboard.

## API Usage

### `POST /scan`

Request:

```json
{
  "url": "http://192.168.1.45/paypal-verify@secure-login.com//account/update/confirm"
}
```

Example `curl` command:

```bash
curl -X POST http://127.0.0.1:5000/scan \
  -H "Content-Type: application/json" \
  -d '{"url": "https://github.com/login"}'
```

Response (`200 OK`):

```json
{
  "url": "https://github.com/login",
  "normalized_url": "https://github.com/login",
  "hostname": "github.com",
  "prediction": "Legitimate",
  "label": 0,
  "risk_probability": 18.2,
  "legitimate_probability": 81.8,
  "risk_level": "Low",
  "triggered_signals": [],
  "features": [ ... ],
  "model_info": {
    "algorithm": "Random Forest Classifier",
    "accuracy": 0.8962,
    "feature_count": 7
  },
  "scanned_at": "2026-12-02T01:30:00+00:00"
}
```

### `GET /health`

Returns server status and loaded model metadata.
