import joblib
import pandas as pd
import shap
from src.features.sentiment import sentiment_score
from src.features.embedder import get_embedding
import numpy as np

def featurize_df(df):
    df['sentiment'] = df['headline_clean'].fillna('').apply(sentiment_score)
    emb = df['headline_clean'].fillna('').apply(get_embedding)
    df['emb_0'] = emb.apply(lambda x: x[0])
    df['emb_1'] = emb.apply(lambda x: x[1])
    return df[['sentiment','emb_0','emb_1']]

def explain(model_path, df):
    model = joblib.load(model_path)
    X = featurize_df(df).values
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    return shap_values
