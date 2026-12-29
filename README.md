# Fashion Retail Customer Segmentation & LTV Engine

**Large-Scale Retail Segmentation** is a high-throughput customer segmentation and lifetime-value (LTV) prediction engine built with **C++ (`pybind11`)**, **Python**, **pandas**, **scikit-learn**, **PyArrow/Parquet**, **Plotly**, and **Streamlit**.

## Architecture Highlights

- **Multithreaded C++ RFM Engine (`cpp/`)**: Factors customer IDs into dense integers and accumulates per-thread local arrays (eliminating hashmap overhead, locks, and Python GIL bottlenecks) via `pybind11`, validated element-for-element against the `pandas` baseline.
- **Measured Scaling Benchmarks (Kaggle H&M Dataset)**:
  - `50,000` rows: `79.82 ms` (`pandas`) → `5.33 ms` (`C++`) (**14.9x**)
  - `200,000` rows: `50.51 ms` → `5.29 ms` (**9.5x**)
  - `500,000` rows: `126.10 ms` → `7.99 ms` (**15.7x**)
  - **`31,788,324` rows:** `8,055.27 ms` → **`273.37 ms`** (**29.4x** speedup)
- **Customer Clustering**: Segments **1.36M unique customers** into 4 actionable profiles (*Loyal High-Spenders*, *Category Loyalists*, *Seasonal Bargain Hunters*, *One-Time Buyers*) using `MiniBatchKMeans` (`k=4`) and 2D PCA.
- **Leakage-Free LTV Prediction**: Gradient Boosting regression trained with a strict time-based split to rank customers into next-quarter spend tiers.

## Project Structure

```text
.
├── cpp/
│   ├── bindings.cpp          # pybind11 module bindings
│   ├── rfm_aggregate.h/.cpp  # Multithreaded dense-array RFM aggregation
│   └── kmeans_core.h/.cpp    # C++ K-Means core
├── python/
│   ├── prep_real_data.py     # Dataset preparation
│   ├── baseline_rfm.py       # Reference pandas RFM aggregation
│   ├── benchmark.py          # Element-wise validation & scaling benchmarks
│   ├── clustering.py         # MiniBatchKMeans & PCA pipeline
│   ├── ltv_model.py          # Time-split Gradient Boosting LTV model
│   └── generate_data.py      # Synthetic dataset generator
├── dashboard/app.py          # Streamlit + Plotly visualization app
├── DOCUMENTATION.md
├── requirements.txt
└── setup.py
```

## Quick Start

### 1. Install Dependencies & Build C++ Extension

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install pybind11
python setup.py build_ext --inplace
```

### 2. Run Pipeline & Benchmarks

```bash
python python/benchmark.py
python python/clustering.py
python python/ltv_model.py
```

### 3. Launch the Dashboard

```bash
streamlit run dashboard/app.py
```

## Entrypoints

This project provides C++/Python pipeline scripts and a Streamlit dashboard rather than an HTTP API:

- `python/prep_real_data.py` — Prepares raw Kaggle H&M transactions into Parquet.
- `python/benchmark.py` — Validates C++ RFM parity against `pandas` and measures latency.
- `python/clustering.py` — Runs `MiniBatchKMeans` (`k=4`) and PCA projection.
- `python/ltv_model.py` — Trains and evaluates the time-split Gradient Boosting LTV model.
- `dashboard/app.py` — Interactive Streamlit + Plotly insights UI.
