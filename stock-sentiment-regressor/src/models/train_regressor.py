import argparse
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error
import joblib
import xgboost as xgb
from src.features.sentiment import sentiment_score
from src.features.embedder import get_embedding
import numpy as np
import os

def featurize(df):
    df['sentiment'] = df['headline_clean'].fillna('').apply(sentiment_score)
    emb = df['headline_clean'].fillna('').apply(get_embedding)
    df['emb_0'] = emb.apply(lambda x: x[0])
    df['emb_1'] = emb.apply(lambda x: x[1])
    df = df.fillna(0)
    X = df[['sentiment','emb_0','emb_1']].values
    y = df['label_return_pct'].fillna(0).values
    return X, y

def train(data_path, model_out):
    df = pd.read_csv(data_path)
    X, y = featurize(df)
    dtrain = xgb.DMatrix(X, label=y)
    params = {'objective':'reg:squarederror','verbosity':0,'seed':42}
    model = xgb.train(params, dtrain, num_boost_round=50)
    # save the booster object with joblib
    os.makedirs(os.path.dirname(model_out), exist_ok=True)
    joblib.dump(model, model_out)
    print(f'Saved XGBoost model to {model_out}')

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data/labeled_headlines.csv')
    p.add_argument('--model_out', default='models/xgb_model.joblib')
    args = p.parse_args()
    train(args.data, args.model_out)
