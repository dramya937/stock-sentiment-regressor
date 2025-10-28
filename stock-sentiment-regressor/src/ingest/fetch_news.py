import pandas as pd
import argparse

def load_headlines(path):
    return pd.read_csv(path, parse_dates=['timestamp'])

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--path', default='data/sample_headlines.csv')
    args = p.parse_args()
    df = load_headlines(args.path)
    print(df.head().to_string(index=False))
