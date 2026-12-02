# Financial Transaction Fraud Detection — Mini Production ML System

## Setup 
```bash
uv venv .venv && source .venv/bin/activate
uv pip install -r requirements.txt

python -m src.data_pipeline
python -m src.train
python -m src.evaluate
python -m tests.predict_batch
python -m serving.benchmark
python -m pytest -q

uvicorn serving.app:app --reload --port 8000