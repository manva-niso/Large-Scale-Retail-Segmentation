# Fashion Retail Customer Segmentation & LTV Engine

**Large-Scale Retail Segmentation** is a high-throughput customer segmentation and lifetime-value (LTV) prediction engine built with **C++17 (`pybind11`)**, **Python**, **pandas**, **scikit-learn**, **PyArrow/Parquet**, **Plotly**, and **Streamlit**.

## Architecture Highlights

- **Multithreaded C++ RFM Engine (`cpp/`)**: Factors customer IDs into dense integers and accumulates per-thread local arrays (eliminating hashmap overhead, locks, and Python GIL bottlenecks) via `pybind11`, validated element-for-element against the `pandas` baseline.
- **Customer Clustering**: Segments **1.36M unique customers** into 4 actionable profiles (*Loyal High-Spenders*, *Category Loyalists*, *Seasonal Bargain Hunters*, *One-Time Buyers*) using `MiniBatchKMeans` (`k=4`) and 2D PCA.
- **Leakage-Free LTV Prediction**: Gradient Boosting regression trained with a strict time-based split to rank customers into next-quarter spend tiers.

## Measured Scaling Benchmarks (Kaggle H&M Dataset)

| Transactions | `pandas` (ms) | C++ (ms) | Speedup |
| ---: | ---: | ---: | ---: |
| 50,000 | 79.82 | 5.33 | **14.9x** |
| 200,000 | 50.51 | 5.29 | **9.5x** |
| 500,000 | 126.10 | 7.99 | **15.7x** |
| **31,788,324** | **8,055.27** | **273.37** | **29.4x** |

## Data & Flow Diagrams

### Processing & ML Pipeline Flow

```mermaid
flowchart LR
  Raw["Kaggle H&M Transactions\n(31.79M rows)"] --> Prep["prep_real_data.py\n(Parquet)"]
  Prep --> Base["baseline_rfm.py\n(pandas)"]
  Prep --> CPP["cpp/rfm_aggregate.cpp\n(pybind11, multithreaded)"]
  Base --> Bench["benchmark.py\n(element-wise parity check)"]
  CPP --> Bench
  CPP --> Clust["clustering.py\n(MiniBatchKMeans k=4 + PCA)"]
  CPP --> LTV["ltv_model.py\n(time-split Gradient Boosting)"]
  Clust --> Dash["dashboard/app.py\n(Streamlit + Plotly)"]
  LTV --> Dash
```

### Data Artifacts

```mermaid
flowchart TD
  T["transactions.parquet"] --> RFM["Dense Customer RFM Arrays"]
  RFM --> Seg["customer_segments.parquet\n(1.36M customers, 4 profiles)"]
  RFM --> Pred["ltv_predictions.parquet\n(next-quarter spend ranks)"]
  Bench["benchmark_results.json"] --> Dash["Streamlit Dashboard"]
  Seg --> Dash
  Pred --> Dash
```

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
├── LICENSE
├── requirements.txt
└── setup.py
```

## Prerequisites & Dataset

- **Build Tools:** C++17 compiler (MSVC Build Tools on Windows, `g++` on Linux, or `clang++` on macOS) and `pybind11`.
- **Dataset:** Download the **Kaggle H&M Personalized Fashion Recommendations** dataset and place it under `data/` before running `python/prep_real_data.py` (or use `python/generate_data.py` for synthetic testing).

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt pybind11
python setup.py build_ext --inplace

python python/benchmark.py
python python/clustering.py
python python/ltv_model.py
streamlit run dashboard/app.py
```

## Entrypoints

- `python/prep_real_data.py` — Prepares raw Kaggle H&M transactions into Parquet.
- `python/benchmark.py` — Validates C++ RFM parity against `pandas` and measures latency.
- `python/clustering.py` — Runs `MiniBatchKMeans` (`k=4`) and PCA projection.
- `python/ltv_model.py` — Trains and evaluates the time-split Gradient Boosting LTV model.
- `dashboard/app.py` — Interactive Streamlit + Plotly insights UI (runs locally; not deployed to GitHub Pages).

## Known Limitations

- Single-node in-memory architecture (Spark/Ray would be needed beyond single-machine RAM).
- Batch pipeline only; no real-time streaming updates or churn model yet.
- Intentionally skipped from GitHub Pages because the benchmark reflects a sub-stage RFM aggregation speedup rather than the full end-to-end runtime.

## License

MIT License. See [LICENSE](LICENSE).
