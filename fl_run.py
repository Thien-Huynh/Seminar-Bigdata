"""Federated learning on FEMNIST with Flower (simulation mode, FedAvg / FedProx).

Examples:
    python fl_run.py --name natural --partition natural            # 1 client per real writer
    python fl_run.py --name iid     --partition iid                # same data shuffled evenly
    python fl_run.py --name prox    --partition natural --mu 0.01  # FedProx
Writes results/<name>.csv with per-round test accuracy/loss and communication cost.
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg
from flwr.simulation import run_simulation

from common import Net, client_loader, evaluate, load_data, num_params, test_loader, train_epochs

RESULTS = Path(__file__).parent / "results"


# ----------------------------------------------------------------------------- client
client_app = ClientApp()


@client_app.train()
def train(msg: Message, context: Context) -> Message:
    cfg = msg.content["config"]
    pid = context.node_config["partition-id"]
    n_clients = context.node_config["num-partitions"]

    torch.set_num_threads(1)
    model = Net()
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    loader = client_loader(cfg["partition"], pid, n_clients, batch_size=int(cfg["batch-size"]))
    loss = train_epochs(model, loader, int(cfg["local-epochs"]), cfg["lr"], mu=cfg["mu"])

    reply = RecordDict({
        "arrays": ArrayRecord(model.state_dict()),
        "metrics": MetricRecord({"train_loss": loss, "num-examples": loader.num_samples}),
    })
    return Message(content=reply, reply_to=msg)


# ----------------------------------------------------------------------------- server
def make_server_app(args, history: list[dict]) -> ServerApp:
    app = ServerApp()
    n_params = num_params(Net())
    # same rounding as Flower's FedAvg.configure_train (truncate, not round)
    per_round_clients = max(2, int(args.fraction * args.clients))
    # float32 weights, one download + one upload per selected client per round
    bytes_per_round = n_params * 4 * 2 * per_round_clients

    @app.main()
    def main(grid: Grid, context: Context) -> None:
        loader = test_loader()
        t0 = time.time()

        def evaluate_fn(server_round: int, arrays: ArrayRecord) -> MetricRecord:
            model = Net()
            model.load_state_dict(arrays.to_torch_state_dict())
            loss, acc = evaluate(model, loader)
            history.append({
                "round": server_round, "test_acc": acc, "test_loss": loss,
                "cum_mb": server_round * bytes_per_round / 1e6,
                "elapsed_s": time.time() - t0,
            })
            print(f"[{args.name}] round {server_round:>3}  acc={acc:.4f}  loss={loss:.4f}")
            return MetricRecord({"accuracy": acc, "loss": loss})

        strategy = FedAvg(fraction_train=args.fraction, fraction_evaluate=0.0,
                          min_train_nodes=2, min_available_nodes=args.clients)
        strategy.start(
            grid=grid,
            initial_arrays=ArrayRecord(Net().state_dict()),
            num_rounds=args.rounds,
            train_config=ConfigRecord({
                "partition": args.partition, "local-epochs": args.local_epochs,
                "lr": args.lr, "batch-size": args.batch_size, "mu": args.mu,
            }),
            evaluate_fn=evaluate_fn,
        )

    return app


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--partition", choices=["natural", "iid"], default="natural",
                   help="natural = one client per real writer; iid = data shuffled evenly")
    p.add_argument("--clients", type=int, default=3597, help="number of clients (max 3597 writers)")
    p.add_argument("--rounds", type=int, default=100)
    p.add_argument("--fraction", type=float, default=0.01, help="client fraction per round")
    p.add_argument("--local-epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.02)
    p.add_argument("--mu", type=float, default=0.0, help="FedProx proximal weight (0 = FedAvg)")
    p.add_argument("--cpus-per-client", type=float, default=1.0)
    args = p.parse_args()

    data = load_data()  # check the cache once before workers start
    if args.partition == "natural":
        args.clients = min(args.clients, len(set(data.writer_train.tolist())))
    RESULTS.mkdir(exist_ok=True)
    history: list[dict] = []

    run_simulation(
        server_app=make_server_app(args, history),
        client_app=client_app,
        num_supernodes=args.clients,
        backend_config={"client_resources": {"num_cpus": args.cpus_per_client, "num_gpus": 0.0}},
    )

    out = RESULTS / f"{args.name}.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
