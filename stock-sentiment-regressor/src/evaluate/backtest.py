# Simple backtest placeholder - in practice you would use daily predictions and simulate portfolio.
import pandas as pd
import argparse

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--preds', default='data/predictions.csv')
    args = p.parse_args()
    try:
        df = pd.read_csv(args.preds)
        print('Predictions head:')
        print(df.head().to_string(index=False))
    except FileNotFoundError:
        print('No predictions file found. Run prediction first.')
