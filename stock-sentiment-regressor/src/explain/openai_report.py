"""Generate a short human-readable explanation using OpenAI.
Requires OPENAI_API_KEY in the environment. This script is optional."""
import os, json, argparse
from src.features.sentiment import sentiment_score
from joblib import load
import textwrap, sys

def load_input(path):
    with open(path) as f:
        return json.load(f)

def generate_prompt(example, prediction, top_features):
    prompt = f"""Given the following news headline and a model prediction, produce a 2-3 sentence explanation for a professional audience.
Headline: {example['headline']}
Ticker: {example['ticker']}
Model predicted return (%): {prediction:.3f}
Top features: {top_features}
Explain concisely why the model produced this prediction."""
    return prompt

def call_openai(prompt):
    try:
        import openai
    except Exception as e:
        print('openai package not installed; skipping call.')
        return None
    key = os.environ.get('OPENAI_API_KEY')
    if not key:
        print('OPENAI_API_KEY not set; skipping OpenAI call.')
        return None
    openai.api_key = key
    resp = openai.ChatCompletion.create(model='gpt-4o', messages=[{'role':'user','content':prompt}])
    return resp['choices'][0]['message']['content']

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--input', default='examples/predict_example.json')
    p.add_argument('--model', default='models/xgb_model.joblib')
    args = p.parse_args()
    ex = load_input(args.input)
    # dummy prediction - this script expects you to supply real prediction numeric & feature list
    pred = 0.92
    top_features = [('sentiment',0.45), ('earnings_flag',0.3)]
    prompt = generate_prompt(ex, pred, top_features)
    print('PROMPT:\n', prompt)
    out = call_openai(prompt)
    if out:
        print('\nOpenAI explanation:\n', out)
    else:
        print('\nNo OpenAI response (see logs).')
