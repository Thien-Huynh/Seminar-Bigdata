"""Draw the figures used in the slides from results/*.csv (no re-training needed).

Outputs to figures/:
  femnist_data.png       - samples per writer + class mix per writer (data slide)
  exp1_fl_vs_central.png - FedAvg (natural split) vs centralized training
  exp2_noniid.png        - natural non-IID vs IID shuffle vs FedProx
  exp3_clients.png       - 36 vs 107 clients per round, by round and by traffic
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import load_data, writer_partitions

ROOT = Path(__file__).parent
RES, FIG = ROOT / "results", ROOT / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})


def read(name):
    f = RES / f"{name}.csv"
    return pd.read_csv(f) if f.exists() else None


def central_line(ax):
    cen = read("centralized")
    if cen is not None:
        ax.axhline(cen["test_acc"].iloc[-1], color="k", ls="--",
                   label=f"Centralized ({int(cen['epoch'].iloc[-1])} epochs)")


def femnist_data_plot(n_show=12):
    """Left: samples per writer. Right: class mix (digits/upper/lower) of a few writers."""
    d = load_data()
    parts = writer_partitions(d.writer_train, 10**9)
    sizes = np.array([len(p) for p in parts])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4))
    a1.hist(sizes, bins=50, color="tab:blue")
    a1.set_xlabel("training samples per writer (client)")
    a1.set_ylabel("# writers")
    a1.set_title(f"FEMNIST: {len(parts):,} writers, {sizes.sum():,} images")
    groups = [("digits 0-9", 0, 10), ("upper A-Z", 10, 36), ("lower a-z", 36, 62)]
    bottom = np.zeros(n_show)
    for (label, lo, hi), color in zip(groups, ["tab:blue", "tab:orange", "tab:green"]):
        frac = np.array([((d.y_train[p] >= lo) & (d.y_train[p] < hi)).mean() for p in parts[:n_show]])
        a2.bar(range(n_show), frac, bottom=bottom, color=color, label=label)
        bottom += frac
    a2.set_xlabel("writer (random sample)")
    a2.set_ylabel("share of samples")
    a2.set_title("Each writer has a different class mix (natural non-IID)")
    a2.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "femnist_data.png")
    plt.close(fig)


def exp1():
    fl = read("natural")
    if fl is None:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(fl["round"], fl["test_acc"], label="FedAvg (3,597 writers, 35/round)")
    central_line(ax)
    ax.set_xlabel("communication round")
    ax.set_ylabel("test accuracy")
    ax.set_title("Federated vs centralized training (FEMNIST)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "exp1_fl_vs_central.png")
    plt.close(fig)


def exp2():
    runs = [("iid", "IID shuffle (reference)", "-"), ("natural", "Natural non-IID (FedAvg)", "-"),
            ("natural_prox", "Natural non-IID + FedProx (μ=0.01)", "--")]
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, label, ls in runs:
        d = read(name)
        if d is not None:
            ax.plot(d["round"], d["test_acc"], ls=ls, label=label)
    central_line(ax)
    ax.set_xlabel("communication round")
    ax.set_ylabel("test accuracy")
    ax.set_title("Effect of data heterogeneity")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "exp2_noniid.png")
    plt.close(fig)


def exp3():
    runs = [("natural", "35 clients/round (1%)"), ("natural_c108", "107 clients/round (3%)")]
    data = [(read(n), l) for n, l in runs if read(n) is not None]
    if not data:
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4))
    for d, label in data:
        a1.plot(d["round"], d["test_acc"], label=label)
        a2.plot(d["cum_mb"], d["test_acc"], label=label)
    a1.set_xlabel("communication round"); a2.set_xlabel("cumulative traffic (MB)")
    for a in (a1, a2):
        a.set_ylabel("test accuracy"); a.legend(loc="lower right")
    fig.suptitle("3x more clients per round: almost the same accuracy, 3x the traffic")
    fig.tight_layout()
    fig.savefig(FIG / "exp3_clients.png")
    plt.close(fig)


if __name__ == "__main__":
    femnist_data_plot()
    exp1()
    exp2()
    exp3()
    print("figures written to", FIG)
