# Seminar: Federated Learning with Flower (FEMNIST)

Simulation of FedAvg / FedProx on one machine (CPU only, Flower 1.44 + PyTorch).

Dataset: FEMNIST (LEAF benchmark): 814k handwritten characters, 62 classes, 3,597 writers.
Each writer is one client, so the data is non-IID by nature. 10% of each writer's images
form the global test set (733k train / 81k test).

## Setup
    python3 -m venv --system-site-packages .venv   # needs torch, matplotlib, pandas
    .venv/bin/pip install "flwr[simulation]" flwr-datasets
    .venv/bin/python prepare_femnist.py            # one-time: download ~200 MB, cache ~600 MB

## Run
    ./run_all.sh quick    # 3 rounds, checks the pipeline (~8 min)
    ./run_all.sh          # full experiments for the slides (~1h15 on 8 cores)

| Run | Setting | Used in |
|---|---|---|
| `centralized`  | all data in one place, 5 epochs | baseline for every figure |
| `natural`      | FedAvg, 1 client per writer, 35 clients/round, 100 rounds, E=2 | exp 1, 2, 3 |
| `iid`          | same, but images shuffled evenly over 3,597 clients | exp 2 |
| `natural_prox` | FedProx, mu = 0.01 | exp 2 |
| `natural_c108` | 107 clients/round | exp 3 |

Single experiment:
    .venv/bin/python fl_run.py --name natural --partition natural --rounds 100
    # --partition natural|iid, --clients, --fraction, --local-epochs, --lr, --mu (FedProx)

Outputs: `results/*.csv` (per round / epoch), `figures/*.png`.
Redraw figures without retraining: `.venv/bin/python plots.py`.

## Files
- `prepare_femnist.py` download FEMNIST, hold out 10% of each writer as test set, save .npy (mmap)
- `common.py`      CNN, data loading, per-writer / IID partition, local training (+FedProx)
- `fl_run.py`      Flower ClientApp/ServerApp + `run_simulation`, logs accuracy and traffic per round
- `centralized.py` baseline trained on all data
- `plots.py`       all figures for the slides
