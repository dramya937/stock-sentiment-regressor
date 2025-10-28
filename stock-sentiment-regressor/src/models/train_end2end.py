# Template script for fine-tuning a transformer model with a regression head.
# This is a starter and may require GPU and more data to be useful.
import argparse
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
import torch
from sklearn.model_selection import train_test_split

def load_data(path):
    df = pd.read_csv(path)
    df = df.dropna(subset=['headline_clean','label_return_pct'])
    return df

class RegressionDataset(torch.utils.data.Dataset):
    def __init__(self, texts, targets, tokenizer, max_len=128):
        self.texts = texts
        self.targets = targets
        self.tokenizer = tokenizer
        self.max_len = max_len
    def __len__(self): return len(self.texts)
    def __getitem__(self, idx):
        t = self.texts[idx]
        r = self.targets[idx]
        enc = self.tokenizer(t, truncation=True, padding='max_length', max_length=self.max_len, return_tensors='pt')
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item['labels'] = torch.tensor(r, dtype=torch.float)
        return item

def main(data_path, model_out, model_name='distilbert-base-uncased'):
    df = load_data(data_path)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    train_texts, val_texts, train_y, val_y = train_test_split(df['headline_clean'].tolist(), df['label_return_pct'].tolist(), test_size=0.2, random_state=42)
    train_ds = RegressionDataset(train_texts, train_y, tokenizer)
    val_ds = RegressionDataset(val_texts, val_y, tokenizer)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=1, problem_type='regression')
    args = TrainingArguments(output_dir='./models/transformer', per_device_train_batch_size=8, num_train_epochs=1, logging_steps=10)
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds)
    trainer.train()
    model.save_pretrained(model_out)
    print('Transformer model saved.')

if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data/labeled_headlines.csv')
    p.add_argument('--out', default='models/transformer_model')
    args = p.parse_args()
    main(args.data, args.out)
