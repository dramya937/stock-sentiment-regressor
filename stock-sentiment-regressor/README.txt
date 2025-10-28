StockSentiment Regressor
========================
Short summary
-------------
Predict short-term stock returns from news headlines. This repo includes a lightweight
XGBoost-based pipeline and an optional Transformer->regression training script. OpenAI
is used only for generating human-readable explanation reports (optional).

Quick start (offline runnable with provided sample data)
-------------------------------------------------------
1. Create a Python virtual environment and activate it:
   python -m venv venv
   source venv/bin/activate   # macOS / Linux
   venv\Scripts\activate    # Windows

2. Install dependencies:
   pip install -r requirements.txt

3. Inspect sample data in data/ (sample_headlines.csv, sample_prices.csv).

4. Preprocess & align labels:
   python src/preprocess/align_labels.py --headlines data/sample_headlines.csv --prices data/sample_prices.csv --horizon 1d

   This creates labeled CSV at data/labeled_headlines.csv

5. Train the XGBoost model:
   python src/models/train_regressor.py --data data/labeled_headlines.csv --model_out models/xgb_model.joblib

6. Run a prediction example:
   python src/cli.py predict --input examples/predict_example.json

7. Generate an explainable report (optional, requires OPENAI_API_KEY in env):
   python src/explain/openai_report.py --input examples/predict_example.json --model models/xgb_model.joblib

Files included
--------------
- data/: sample CSVs for headlines & prices
- src/ingest/: scripts that load the sample CSVs (placeholders for real APIs)
- src/preprocess/: cleaning & label alignment script
- src/features/: simple rule-based sentiment extractor + embedder placeholder
- src/models/: XGBoost training script + simple evaluation
- src/evaluate/: backtest placeholder
- src/explain/: SHAP explainer + OpenAI report generator (OpenAI usage optional)
- src/cli.py: small CLI for predict and train convenience
- notebooks/: starter notebook (optional)
- examples/: example input & expected output
- requirements.txt: required packages list
- README.txt: this file

Notes & caveats
--------------
- The transformer's training script is provided as a template only and may need GPU/time to run.
- OpenAI usage is optional and used only for generating human-readable explanation text.
- This repo is a starter template and intended for educational / prototyping use.
- NOT financial advice. Use at your own risk.

