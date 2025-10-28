import pandas as pd
import argparse

def load_prices(path):
    return pd.read_csv(path, parse_dates=['timestamp'])

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--path', default='data/sample_prices.csv')
    args = p.parse_args()
    df = load_prices(args.path)
    print(df.head().to_string(index=False))
