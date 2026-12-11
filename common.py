"""Shared helpers: CNN model, FEMNIST loading, partitioning, train/eval loops.

FEMNIST (LEAF): 733k train / 81k test images, 62 classes, 3,597 writers.
Run prepare_femnist.py once first. Partitions:
  "natural" = one client per real writer (genuine non-IID)
  "iid"     = the same images shuffled evenly across clients (reference point)
Images stay uint8 in an mmap and are normalized per batch.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DATA_DIR = Path(__file__).parent / "data"
DEVICE = torch.device("cpu")  # small CNN: CPU is enough


# ----------------------------------------------------------------------------- model
class Net(nn.Module):
    """Small CNN for 28x28 grayscale characters."""

    def __init__(self, num_classes: int = 62) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 5)
        self.conv2 = nn.Conv2d(16, 32, 5)
        self.fc1 = nn.Linear(32 * 4 * 4, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        return self.fc2(F.relu(self.fc1(x.flatten(1))))


def num_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# ----------------------------------------------------------------------------- data
@dataclass
class Data:
    x_train: "_Lazy"     # uint8 rows of the mmap, read on demand
    y_train: np.ndarray
    x_test: np.ndarray   # uint8 (N, 28, 28)
    y_test: np.ndarray
    writer_train: np.ndarray
    num_classes: int
    mean: float
    std: float


class _Lazy:
    """Index view over an mmap array so x_train[idx] only reads the rows it needs."""

    def __init__(self, arr, idx):
        self.arr, self.idx = arr, idx

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        return np.asarray(self.arr[self.idx[i]])  # keeps the caller's row order


@lru_cache(maxsize=1)
def load_data() -> Data:
    d = DATA_DIR / "femnist"
    if not (d / "meta.json").exists():
        raise FileNotFoundError("FEMNIST cache missing: run `python prepare_femnist.py` first")
    meta = json.loads((d / "meta.json").read_text())
    x = np.load(d / "x.npy", mmap_mode="r")
    y = np.load(d / "y.npy").astype(np.int64)
    w = np.load(d / "writer.npy")
    test = np.load(d / "is_test.npy")
    tr_idx, te_idx = np.flatnonzero(~test), np.flatnonzero(test)
    return Data(_Lazy(x, tr_idx), y[tr_idx], np.asarray(x[te_idx]), y[te_idx], w[tr_idx],
                meta["num_classes"], meta["mean"], meta["std"])


class ArrayLoader:
    """Minimal batch iterator over uint8 images; normalizes each batch on the fly."""

    def __init__(self, data: Data, x, y, batch_size: int, shuffle: bool, seed: int = 0):
        self.data, self.x, self.y = data, x, y
        self.batch_size, self.shuffle = batch_size, shuffle
        self.rng = np.random.default_rng(seed)
        self.num_samples = len(y)

    def __len__(self):
        return -(-self.num_samples // self.batch_size)

    def __iter__(self):
        order = self.rng.permutation(self.num_samples) if self.shuffle else np.arange(self.num_samples)
        for s in range(0, self.num_samples, self.batch_size):
            b = order[s:s + self.batch_size]
            if isinstance(self.x, _Lazy):
                b = np.sort(b)  # sorted reads are faster on the mmap
            xb = torch.from_numpy(np.asarray(self.x[b], dtype=np.float32))
            xb = (xb / 255.0 - self.data.mean) / self.data.std
            yield xb.unsqueeze(1), torch.from_numpy(np.asarray(self.y[b], dtype=np.int64))


def writer_partitions(writers: np.ndarray, num_clients: int, seed: int = 42) -> list[np.ndarray]:
    """One client per writer. Picks `num_clients` random writers (all if num_clients >= #writers)."""
    order = np.argsort(writers, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(writers[order])) + 1)
    pick = np.random.default_rng(seed).permutation(len(groups))[:num_clients]
    return [groups[i] for i in pick]


@lru_cache(maxsize=2)
def get_partitions(num_clients: int, partition: str, seed: int = 42) -> list[np.ndarray]:
    d = load_data()
    if partition == "natural":
        return writer_partitions(d.writer_train, num_clients, seed)
    if partition == "iid":
        rng = np.random.default_rng(seed)
        return list(np.array_split(rng.permutation(len(d.y_train)), num_clients))
    raise ValueError(f"unknown partition {partition!r} (use 'natural' or 'iid')")


def client_loader(partition: str, partition_id: int, num_clients: int,
                  batch_size: int = 32, seed: int = 42) -> ArrayLoader:
    d = load_data()
    idx = np.sort(get_partitions(num_clients, partition, seed)[partition_id])
    x = d.x_train[idx]  # materialize this client's few hundred images
    return ArrayLoader(d, x, d.y_train[idx], batch_size, shuffle=True, seed=partition_id)


def train_loader_all(batch_size: int) -> ArrayLoader:
    d = load_data()
    return ArrayLoader(d, d.x_train, d.y_train, batch_size, shuffle=True, seed=42)


def test_loader(batch_size: int = 1024) -> ArrayLoader:
    d = load_data()
    return ArrayLoader(d, d.x_test, d.y_test, batch_size, shuffle=False)


# ----------------------------------------------------------------------------- train / eval
def train_epochs(model: nn.Module, loader, epochs: int, lr: float, mu: float = 0.0) -> float:
    """Local SGD. mu > 0 adds the FedProx proximal term mu/2 * ||w - w_global||^2."""
    model.to(DEVICE).train()
    global_params = [p.detach().clone() for p in model.parameters()] if mu > 0 else None
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    total, count = 0.0, 0
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            if global_params is not None:
                prox = sum(((p - g) ** 2).sum() for p, g in zip(model.parameters(), global_params))
                loss = loss + (mu / 2) * prox
            loss.backward()
            opt.step()
            total += loss.item() * len(yb)
            count += len(yb)
    return total / max(count, 1)


@torch.no_grad()
def evaluate(model: nn.Module, loader) -> tuple[float, float]:
    """Return (loss, accuracy)."""
    model.to(DEVICE).eval()
    loss, correct, n = 0.0, 0, 0
    for xb, yb in loader:
        out = model(xb)
        loss += F.cross_entropy(out, yb, reduction="sum").item()
        correct += (out.argmax(1) == yb).sum().item()
        n += len(yb)
    return loss / n, correct / n
