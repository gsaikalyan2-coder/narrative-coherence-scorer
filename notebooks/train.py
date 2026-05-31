"""
Standalone training script — run locally or on Kaggle GPU.

Usage:
    python train.py --output_dir ./checkpoints

Requires:
    pip install transformers torch scikit-learn
"""
import argparse, json, torch, numpy as np, time, os
from torch import nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    DistilBertTokenizer,
    DistilBertForSequenceClassification,
    get_linear_schedule_with_warmup
)
from torch.optim import AdamW
from sklearn.metrics import accuracy_score, f1_score

parser = argparse.ArgumentParser()
parser.add_argument("--output_dir", default="./checkpoints")
parser.add_argument("--train_file",  default="data/processed/train.csv")
parser.add_argument("--val_file",    default="data/processed/val.csv")
parser.add_argument("--epochs",      type=int,   default=2)
parser.add_argument("--batch_size",  type=int,   default=16)
parser.add_argument("--max_len",     type=int,   default=96)
parser.add_argument("--lr",          type=float, default=2e-5)
parser.add_argument("--train_size",  type=int,   default=5000)
args = parser.parse_args()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")
os.makedirs(args.output_dir, exist_ok=True)

import pandas as pd

def df_to_records(df):
    records = []
    for _, row in df.iterrows():
        records.append({
            "text":  str(row["story"]),
            "label": int(row["label"])
        })
    return records

class DS(Dataset):
    def __init__(self, data, tok, ml=96):
        self.data = data
        self.tok  = tok
        self.ml   = ml
    def __len__(self): return len(self.data)
    def __getitem__(self, i):
        e   = self.data[i]
        enc = self.tok(e["text"], max_length=self.ml,
                       truncation=True, padding="max_length",
                       return_tensors="pt")
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label":          torch.tensor(e["label"], dtype=torch.long)
        }

def sample(data, n, seed=42):
    rng = np.random.default_rng(seed)
    coh = [i for i,e in enumerate(data) if e["label"]==1]
    inc = [i for i,e in enumerate(data) if e["label"]==0]
    n2  = n // 2
    idx = (rng.choice(coh, size=min(n2,len(coh)), replace=False).tolist() +
           rng.choice(inc, size=min(n2,len(inc)), replace=False).tolist())
    rng.shuffle(idx)
    return [data[i] for i in idx]

print("Loading data...")
train_df = pd.read_csv(args.train_file)
val_df   = pd.read_csv(args.val_file)
train_d  = sample(df_to_records(train_df), args.train_size)
val_d    = df_to_records(val_df)
print(f"Train: {len(train_d)}  Val: {len(val_d)}")

tok = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
train_loader = DataLoader(DS(train_d, tok, args.max_len),
                          batch_size=args.batch_size, shuffle=True)
val_loader   = DataLoader(DS(val_d,   tok, args.max_len),
                          batch_size=args.batch_size, shuffle=False)

model = DistilBertForSequenceClassification.from_pretrained(
    "distilbert-base-uncased", num_labels=2
).to(DEVICE)
for i in range(2):
    for p in model.distilbert.transformer.layer[i].parameters():
        p.requires_grad = False

total_steps = len(train_loader) * args.epochs
optimizer   = AdamW([p for p in model.parameters() if p.requires_grad],
                     lr=args.lr, weight_decay=0.01)
scheduler   = get_linear_schedule_with_warmup(
    optimizer, int(total_steps*0.1), total_steps)
loss_fn     = nn.CrossEntropyLoss()

best_acc  = 0.0
SAVE_PATH = os.path.join(args.output_dir, "best_model.pt")

for epoch in range(1, args.epochs+1):
    model.train()
    ap, al = [], []
    for batch in train_loader:
        ids  = batch["input_ids"].to(DEVICE)
        mask = batch["attention_mask"].to(DEVICE)
        labs = batch["label"].to(DEVICE)
        optimizer.zero_grad()
        out  = model(input_ids=ids, attention_mask=mask)
        loss = loss_fn(out.logits, labs)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step(); scheduler.step()
        ap += out.logits.argmax(-1).cpu().tolist()
        al += labs.cpu().tolist()
    tr_acc = accuracy_score(al, ap)

    model.eval()
    vp, vl = [], []
    with torch.no_grad():
        for batch in val_loader:
            out = model(input_ids=batch["input_ids"].to(DEVICE),
                        attention_mask=batch["attention_mask"].to(DEVICE))
            vp += out.logits.argmax(-1).cpu().tolist()
            vl += batch["label"].tolist()
    val_acc = accuracy_score(vl, vp)
    val_f1  = f1_score(vl, vp, average="macro")
    print(f"Epoch {epoch}: train={tr_acc:.4f}  val={val_acc:.4f}  f1={val_f1:.4f}")

    if val_acc > best_acc:
        best_acc = val_acc
        torch.save({
            "epoch": epoch, "model_state": model.state_dict(),
            "val_acc": val_acc, "val_f1": val_f1, "val_loss": 0.0,
            "model_type": "distilbert-base-uncased", "max_length": args.max_len,
        }, SAVE_PATH)
        print(f"  Saved best_model.pt  val_acc={val_acc:.4f}")

print(f"Done. Model saved to {SAVE_PATH}")
