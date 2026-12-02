# Financial Transaction Fraud Detection — Mini Production ML System
An end-to-end machine learning pipeline and serving system for detecting fraudulent credit card transactions. It covers leakage-free data preprocessing, model training with threshold tuning, offline evaluation, batch scoring, real-time FastAPI inference (with a rule-based fallback), latency/throughput benchmarking, automated testing, and Docker packaging.

---

## Project Structure

```text
.
├── artifacts/                      # Saved preprocessor, trained models, processed splits, and JSON reports
├── data/
│   ├── cc_fraud.csv                # Raw 10,000-row transaction dataset
│   ├── test_set.csv                # Held-out 15% test split (without labels) for batch scoring
│   ├── test_predictions.csv        # Output predictions from batch scoring
│   └── benchmark_batch_out.csv     # Output generated during batch throughput benchmarking
├── serving/
│   ├── app.py                  # FastAPI service (/health, /predict) with heuristic fallback
│   ├── schemas.py              # Pydantic request and response validation schemas
│   └── benchmark.py            # Benchmarks API latency (p50/p95/p99) and batch throughput
├── src/
│   ├── data_pipeline.py        # Chronological 70/15/15 split, feature engineering, preprocessing
│   ├── train.py                # Trains Logistic Regression & LightGBM and tunes decision thresholds
│   └── evaluate.py             # Evaluates saved models on the held-out test set
├── tests/
│   ├── predict_batch.py            # Batch scorer for CSV files
│   └── test_pipeline_and_api.py    # End-to-end pytest suite for pipeline, training, and API call
├── Dockerfile                      # Container image definition (python:3.12-slim + libgomp1)
├── requirements.txt                # Pinned Python dependencies
└── README.md

```

## Setup 
```bash
uv venv .venv && source .venv/bin/activate
uv pip install -r requirements.txt

# Execute the scripts with following commands in given order
python -m src.data_pipeline         # data processing, FE, and split
python -m src.train                 # model training, tuning and saving
python -m src.evaluate              # model evaluation
python -m tests.predict_batch       # batch prediction
python -m serving.benchmark         # benchmarking batch processing and api calls
python -m pytest -q                 # testing whole pipeline on sample dataset

uvicorn serving.app:app --reload --port 8000       # launch the fastapi app on localhost port 8000/docs

```
Although it was optional, I have generated the docker image for the whole assignment (Dockerfile included) and placed inside the
submission .zip as .tar file.
