import argparse, json
import pandas as pd
from src.features.sentiment import sentiment_score
from src.features.embedder import get_embedding
import joblib
import numpy as np
import os

def predict_single(example_path, model_path='models/xgb_model.joblib'):
    ex = json.load(open(example_path))
    # featurize
    s = sentiment_score(ex.get('headline',''))
    emb = get_embedding(ex.get('headline',''))
    X = np.array([[s, emb[0], emb[1]]])
    model = joblib.load(model_path)
    try:
        import xgboost as xgb
        d = xgb.DMatrix(X)
        pred = model.predict(d)[0]
    except Exception:
        pred = model.predict(X)[0]
    out = {'pred_return_pct': float(pred), 'horizon':'1d', 'confidence': 0.5}
    print(json.dumps(out, indent=2))
    return out

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=['predict'])
    p.add_argument('--input', default='examples/predict_example.json')
    p.add_argument('--model', default='models/xgb_model.joblib')
    args = p.parse_args()
    if args.command == 'predict':
        predict_single(args.input, args.model)
