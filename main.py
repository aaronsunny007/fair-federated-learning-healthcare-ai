from typing import Dict, List, Optional, Tuple
import os

import flwr as fl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from flwr.server.strategy import FedAvg

from client import create_client
from utils import load_and_preprocess_data, partition_data

RESULTS = {}


class FairFedAvg(FedAvg):
    """Custom FedAvg strategy to record global model metrics."""

    def __init__(self, experiment_name: str, **kwargs):
        super().__init__(**kwargs)
        self.experiment_name = experiment_name
        self.metrics_log = []

    def aggregate_evaluate(
        self,
        server_round: int,
        results: List[Tuple[fl.server.client_proxy.ClientProxy, fl.common.EvaluateRes]],
        failures: List[BaseException],
    ) -> Tuple[Optional[float], Dict[str, fl.common.Scalar]]:

        if not results:
            print(f"\n⚠️ No results received in round {server_round}")
            return None, {}

        loss_aggregated, _ = super().aggregate_evaluate(server_round, results, failures)

        accuracies = [r.metrics.get("accuracy", 0) for _, r in results]
        eods = [r.metrics.get("eod", 0) for _, r in results]

        avg_accuracy = float(np.mean(accuracies))
        avg_eod = float(np.mean(eods))

        self.metrics_log.append(
            {
                "round": server_round,
                "loss": float(loss_aggregated) if loss_aggregated is not None else None,
                "accuracy": avg_accuracy,
                "eod": avg_eod,
            }
        )

        print(f"\n--- {self.experiment_name} | Round {server_round} ---")
        print(f"Loss: {loss_aggregated}, Accuracy: {avg_accuracy:.4f}, EOD: {avg_eod:.4f}")
        print("------------------------------------------------------")

        return loss_aggregated, {"accuracy": avg_accuracy, "eod": avg_eod}


def run_simulation(
    experiment_name: str,
    num_clients: int,
    num_rounds: int,
    use_reweighing: bool,
    client_datasets,
    global_test_dataset,
):
    print("\n=======================================================")
    print(f"STARTING SIMULATION: {experiment_name}")
    print("=======================================================")

    def client_fn(cid: str) -> fl.client.Client:
        client_id = int(cid)
        local_dataset = client_datasets[client_id]
        return create_client(client_id, local_dataset, global_test_dataset, use_reweighing)

    strategy = FairFedAvg(
        experiment_name=experiment_name,
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=num_clients,
        min_evaluate_clients=num_clients,
        min_available_clients=num_clients,
    )

    fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=num_clients,
        config=fl.server.ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
        client_resources={"num_cpus": 1},
        ray_init_args={"ignore_reinit_error": True},
    )

    RESULTS[experiment_name] = strategy.metrics_log


def save_results():
    os.makedirs("results", exist_ok=True)

    all_rows = []
    for experiment_name, logs in RESULTS.items():
        for row in logs:
            row_copy = row.copy()
            row_copy["experiment"] = experiment_name
            all_rows.append(row_copy)

    df = pd.DataFrame(all_rows)

    if df.empty:
        print("⚠️ No results to save.")
        return

    df.to_csv("results/simulation_results.csv", index=False)
    print("\n✅ Saved results to results/simulation_results.csv")

    for metric in ["accuracy", "eod"]:
        plt.figure(figsize=(8, 5))

        for experiment_name in df["experiment"].unique():
            sub = df[df["experiment"] == experiment_name]
            plt.plot(sub["round"], sub[metric], marker="o", label=experiment_name)

        plt.xlabel("Round")
        plt.ylabel(metric.upper())
        plt.title(f"{metric.upper()} over Federated Rounds")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(f"results/{metric}_plot.png")
        plt.close()

    print("✅ Saved plots to results/")


if __name__ == "__main__":
    NUM_CLIENTS = 2
    NUM_ROUNDS = 2

    print("Loading and preprocessing data...")
    aif_dataset = load_and_preprocess_data()

    print("Partitioning data...")
    client_datasets, global_test_dataset = partition_data(
        aif_dataset, num_clients=NUM_CLIENTS
    )

    run_simulation(
        experiment_name="Baseline FL",
        num_clients=NUM_CLIENTS,
        num_rounds=NUM_ROUNDS,
        use_reweighing=False,
        client_datasets=client_datasets,
        global_test_dataset=global_test_dataset,
    )

    run_simulation(
        experiment_name="Fair FL (Local Reweighing)",
        num_clients=NUM_CLIENTS,
        num_rounds=NUM_ROUNDS,
        use_reweighing=True,
        client_datasets=client_datasets,
        global_test_dataset=global_test_dataset,
    )

    save_results()
    print("\n🚀 Done.")