"""Centralized baseline: same CNN and optimizer, all FEMNIST training data in one place.

    python centralized.py --epochs 5
Writes results/centralized.csv (one row per epoch).
"""
import argparse
import csv
import time
from pathlib import Path

import torch

from common import Net, evaluate, load_data, test_loader, train_epochs, train_loader_all

p = argparse.ArgumentParser()
p.add_argument("--epochs", type=int, default=5)
p.add_argument("--batch-size", type=int, default=64)
p.add_argument("--lr", type=float, default=0.01)
args = p.parse_args()

torch.manual_seed(42)
data = load_data()
loader = train_loader_all(args.batch_size)
tl = test_loader()
model = Net(data.num_classes)

rows, t0 = [], time.time()
loss, acc = evaluate(model, tl)
rows.append({"epoch": 0, "test_acc": acc, "test_loss": loss, "elapsed_s": 0.0})
for ep in range(1, args.epochs + 1):
    train_epochs(model, loader, 1, args.lr)
    loss, acc = evaluate(model, tl)
    rows.append({"epoch": ep, "test_acc": acc, "test_loss": loss, "elapsed_s": time.time() - t0})
    print(f"[centralized] epoch {ep:>3}  acc={acc:.4f}  loss={loss:.4f}  "
          f"({time.time() - t0:.0f}s)")

out = Path(__file__).parent / "results"
out.mkdir(exist_ok=True)
f_out = out / "centralized.csv"
with f_out.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print("saved", f_out)
