# Bias-Variance & Regularization Explorer

An interactive Streamlit + Plotly web app for building intuition around **underfitting (high bias)**, **overfitting (high variance)**, **learning curves**, and **L1/L2 regularization** (**Lasso**, **Ridge**, and **Elastic Net**).
working website : overfitting-and-regularization-explorer-hlptwscxrq28q2dczsyrrn.streamlit.app

## Features

- **5-Second Presets** for instant visual intuition:
  - `Overfitting (High Variance)` — degree 15 with small noisy data and no regularization
  - `Underfitting (High Bias)` — degree 1 straight line
  - `Good Fit (Sweet Spot)` — balanced polynomial degree
  - `Lasso Sparsity Magic` — degree 15 with Lasso zeroing out unneeded weights
  - `Ridge Shrinkage` — degree 15 with Ridge smoothly shrinking weights
  - `Over-Regularized (Bias)` — excessive regularization collapsing the model back to underfitting
- **Interactive Controls:**
  - Polynomial degree (`1` to `20`)
  - Regularization type (`None`, `Ridge`, `Lasso`, `Elastic Net`)
  - Regularization strength (`log10(alpha)`) and Elastic Net `l1_ratio`
  - Number of training points (`N`) and noise level (`sigma`)
  - Choice of underlying ground-truth function (`Sine Wave`, `Polynomial + Ripple`, `Step-like Sigmoid`)
- **4 Live Interactive Charts:**
  1. **Data Points, True Function & Fitted Curve**
  2. **Learning Curve** (train vs. validation MSE as training set size grows)
  3. **Bias-Variance Tradeoff** (train vs. validation MSE across degrees `1`–`20`)
  4. **Standardized Coefficient Magnitudes** (shows Lasso zeroing features out and Ridge shrinking weights)
- **Plain-English Verdict:** Automatically diagnoses `"High variance: you're overfitting"`, `"High bias: underfitting"`, or `"Good fit"` with actionable guidance.

## Tech Stack

- [Streamlit](https://streamlit.io/)
- [Plotly](https://plotly.com/python/)
- [scikit-learn](https://scikit-learn.org/)
- [NumPy](https://numpy.org/)

## Setup & Run Locally

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the app:
   ```bash
   streamlit run app.py
   ```
3. Open the local URL shown in your terminal (usually `http://localhost:8501`).

## Project Structure

```text
.
├── app.py              # Streamlit app and Plotly visualizations
├── requirements.txt    # Python dependencies
├── .gitignore          # Files excluded from version control
└── README.md           # Project documentation
```
