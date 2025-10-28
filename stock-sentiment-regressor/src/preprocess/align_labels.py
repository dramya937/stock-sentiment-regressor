import pandas as pd
import argparse
from datetime import timedelta
from pathlib import Path
from src.preprocess.clean_text import clean_text

def align_labels(headlines_path, prices_path, horizon='1d', out_path='data/labeled_headlines.csv'):
    # simple time-aligned forward return calculation using sample data
    h = pd.read_csv(headlines_path, parse_dates=['timestamp'])
    p = pd.read_csv(prices_path, parse_dates=['timestamp'])

    # For simplicity, use daily close at same date -> next available close as forward label
    p_sorted = p.sort_values(['ticker','timestamp'])
    # Resample to calendar daily close: pivot approach for the toy sample
    p_sorted['date'] = p_sorted['timestamp'].dt.date
    closes = p_sorted.groupby(['ticker','date']).last().reset_index()[['ticker','date','close']]
    # merge headline by date
    h['date'] = h['timestamp'].dt.date
    merged = pd.merge(h, closes, on=['ticker','date'], how='left')
    # get next-day close
    merged['date_next'] = pd.to_datetime(merged['date']) + pd.Timedelta(days=1)
    merged['date_next'] = merged['date_next'].dt.date
    closes_next = closes.rename(columns={'date':'date_next','close':'close_next'})
    merged = pd.merge(merged, closes_next, on=['ticker','date_next'], how='left')
    merged['label_return_pct'] = (merged['close_next'] - merged['close'])/merged['close']*100.0
    merged['headline_clean'] = merged['headline'].apply(clean_text)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_path, index=False)
    print(f'Wrote labeled file to {out_path}')

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--headlines', default='data/sample_headlines.csv')
    p.add_argument('--prices', default='data/sample_prices.csv')
    p.add_argument('--horizon', default='1d')
    p.add_argument('--out', default='data/labeled_headlines.csv')
    args = p.parse_args()
    align_labels(args.headlines, args.prices, args.horizon, args.out)
