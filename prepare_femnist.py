"""Download FEMNIST (LEAF benchmark, via Hugging Face flwrlabs/femnist) and cache it as .npy.

FEMNIST: 814,277 handwritten 28x28 characters, 62 classes (0-9, A-Z, a-z), 3,597 writers.
Each writer is one natural federated client (real non-IID data).

Output data/femnist/:
  x.npy (uint8, N x 28 x 28)   y.npy (int16)   writer.npy (int32 writer index)
  is_test.npy (bool, 10% of each writer's samples held out)   meta.json (mean/std, counts)
Arrays are opened with mmap so all simulation workers share one copy in memory.
"""
import json
from pathlib import Path

import numpy as np
from datasets import load_dataset

ROOT = Path(__file__).parent / "data"
OUT = ROOT / "femnist"
SEED = 42


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("flwrlabs/femnist", split="train", cache_dir=str(ROOT / "hf"))
    n = len(ds)
    print(f"{n} samples, decoding images...")

    x = np.empty((n, 28, 28), dtype=np.uint8)
    bs = 20_000
    for s in range(0, n, bs):
        batch = ds[s:s + bs]["image"]
        x[s:s + len(batch)] = np.stack([np.asarray(im.convert("L")) for im in batch])
        print(f"  {min(s + bs, n)}/{n}", end="\r")
    print()

    y = np.asarray(ds["character"], dtype=np.int16)
    writer_names = np.asarray(ds["writer_id"])
    uniq, writer = np.unique(writer_names, return_inverse=True)

    # Hold out 10% of every writer's samples as the global test set (LEAF-style split).
    rng = np.random.default_rng(SEED)
    is_test = np.zeros(n, dtype=bool)
    order = np.argsort(writer, kind="stable")
    bounds = np.flatnonzero(np.diff(writer[order])) + 1
    for grp in np.split(order, bounds):
        # at least 1 test sample, but always leave at least 1 for training
        k = min(max(1, int(round(0.1 * len(grp)))), len(grp) - 1)
        is_test[rng.choice(grp, size=k, replace=False)] = True

    train_px = x[~is_test].astype(np.float32) / 255.0
    meta = {
        "num_samples": int(n), "num_train": int((~is_test).sum()), "num_test": int(is_test.sum()),
        "num_writers": int(len(uniq)), "num_classes": 62,
        "mean": float(train_px.mean()), "std": float(train_px.std()),
    }
    del train_px

    np.save(OUT / "x.npy", x)
    np.save(OUT / "y.npy", y)
    np.save(OUT / "writer.npy", writer.astype(np.int32))
    np.save(OUT / "is_test.npy", is_test)
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
