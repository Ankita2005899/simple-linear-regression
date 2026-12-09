# 📈 Simple Linear Regression — Mumbai House Price Prediction

Predicts property price (`price_lakh`) from a **single input feature** (`area` in sq. ft.) using Ordinary Least Squares Linear Regression on real Mumbai housing listings (`data/housing.csv`), with an interactive Streamlit dashboard (`app.py`).

## ✨ Output Plot

<p align="center">
  <img src="docs/screenshots/regression-output.png" alt="Simple Linear Regression Scatter and Fit Line" width="90%" />
</p>

- **Dataset**: 55,222 cleaned Mumbai listings (`area` vs `price_lakh`)
- **Fitted Trend**: `price_lakh = 0.2374 × area - 75.30` (`R² = 0.511`, `RMSE = 111.0 lakh`)

## 🚀 Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
