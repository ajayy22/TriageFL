"""
Runs the core experiment: plain FedAvg (no defence) vs TriageFL, under
each of the three attacks, on the 10-hospital non-IID MNIST split.

This is the quickest way to see TriageFL actually working end to end.
For the full comparison against Krum/Multi-Krum/Trimmed Mean across
multiple random seeds, see run_full_sweep.py instead - that one takes
a lot longer to run but is what the paper's results section needs.

Run with:
    python main.py

Writes to results/:
    accuracy_<attack>.png    per-round accuracy, baseline vs TriageFL
    summary_comparison.png   final accuracy across all three attacks
    metrics_summary.csv      detection recall / false-positive rate / accuracy / timing
    results.json             full per-round detail for every attack type,
                              including every client's raw layer scores -
                              this is what app.py's dashboard reads
"""
import copy
import csv
import json
import os
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import *
from utils.data_loader import load_data, split_data, get_test_loader
from client.client import SimpleCNN
from simulation import seed_everything, set_attack_type, run_simulation

ATTACKER_IDS = [0, 1]
ATTACK_TYPES = ["label_flip", "scaling", "noise"]
BASE_SEED = 42


def plot_accuracy(attack_type, baseline_hist, triage_hist):
    rounds = list(range(1, NUM_ROUNDS + 1))
    plt.figure(figsize=(7, 5))
    plt.plot(rounds, baseline_hist["accuracy"], marker="o", label="FedAvg (no defence)")
    plt.plot(rounds, triage_hist["accuracy"], marker="s", label="TriageFL (3-layer defence)")
    plt.xlabel("Round")
    plt.ylabel("Global model test accuracy (%)")
    plt.title(f"Accuracy vs round - {attack_type} attack ({len(ATTACKER_IDS)}/{NUM_CLIENTS} malicious)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, f"accuracy_{attack_type}.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  saved {out_path}")


def plot_combined(all_results):
    attack_types = list(all_results.keys())
    baseline_final = [all_results[a]["baseline"]["accuracy"][-1] for a in attack_types]
    triage_final = [all_results[a]["triage"]["accuracy"][-1] for a in attack_types]

    x = np.arange(len(attack_types))
    width = 0.35
    plt.figure(figsize=(8, 5))
    plt.bar(x - width / 2, baseline_final, width, label="FedAvg (no defence)")
    plt.bar(x + width / 2, triage_final, width, label="TriageFL (3-layer defence)")
    plt.xticks(x, attack_types)
    plt.ylabel("Final round test accuracy (%)")
    plt.title("Final accuracy: FedAvg vs TriageFL by attack type")
    plt.legend()
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "summary_comparison.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  saved {out_path}")


def save_metrics_table(metrics_summary):
    out_path = os.path.join(RESULTS_DIR, "metrics_summary.csv")
    fieldnames = list(metrics_summary[0].keys())
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in metrics_summary:
            writer.writerow(row)
    print(f"  saved {out_path}")


def save_results_json(all_results, metrics_summary, attacker_ids):
    """Dumps everything the dashboard needs so it can show real results
    without re-running training itself: full accuracy/TP/FP/FN curves
    plus every client's raw layer-1/2/3 scores, for both baseline and
    TriageFL, across all three attacks."""
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": {
            "NUM_CLIENTS": NUM_CLIENTS,
            "NUM_ATTACKERS": NUM_ATTACKERS,
            "NUM_ROUNDS": NUM_ROUNDS,
            "LOCAL_EPOCHS": LOCAL_EPOCHS,
            "BATCH_SIZE": BATCH_SIZE,
            "LEARNING_RATE": LEARNING_RATE,
            "COSINE_THRESHOLD": COSINE_THRESHOLD,
            "VARIANCE_THRESHOLD": VARIANCE_THRESHOLD,
            "HISTORY_WINDOW": HISTORY_WINDOW,
            "ANOMALY_THRESHOLD": ANOMALY_THRESHOLD,
        },
        "attacker_ids": list(attacker_ids),
        "attack_types": ATTACK_TYPES,
        "results": all_results,
        "metrics_summary": metrics_summary,
    }
    out_path = os.path.join(RESULTS_DIR, "results.json")
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"  saved {out_path}")


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("Loading MNIST...")
    seed_everything(BASE_SEED)
    train_dataset, test_dataset = load_data()

    print("Splitting data across 10 hospitals (non-IID)...")
    loaders = split_data(train_dataset)
    test_loader = get_test_loader(test_dataset)

    # both the baseline and TriageFL runs for a given attack type start
    # from the same initial weights, so the comparison is fair
    seed_everything(BASE_SEED)
    init_weights = copy.deepcopy(SimpleCNN().state_dict())

    all_results = {}
    metrics_summary = []

    for idx, attack_type in enumerate(ATTACK_TYPES):
        print(f"\n{'#' * 60}\n ATTACK TYPE: {attack_type}\n{'#' * 60}")
        set_attack_type(attack_type)
        run_seed = BASE_SEED + idx

        print("\n-- Running FedAvg baseline (no defence) --")
        baseline_hist = run_simulation(
            loaders, test_loader, init_weights, ATTACKER_IDS, use_defense=False, seed=run_seed
        )

        print("\n-- Running TriageFL (3-layer defence) --")
        triage_hist = run_simulation(
            loaders, test_loader, init_weights, ATTACKER_IDS, use_defense=True, seed=run_seed
        )

        all_results[attack_type] = {"baseline": baseline_hist, "triage": triage_hist}
        plot_accuracy(attack_type, baseline_hist, triage_hist)

        total_tp = sum(triage_hist["tp"])
        total_fp = sum(triage_hist["fp"])
        total_fn = sum(triage_hist["fn"])
        honest_instances = (NUM_CLIENTS - len(ATTACKER_IDS)) * NUM_ROUNDS
        attacker_instances = len(ATTACKER_IDS) * NUM_ROUNDS

        detection_recall = total_tp / attacker_instances if attacker_instances else 0.0
        false_positive_rate = total_fp / honest_instances if honest_instances else 0.0
        detection_accuracy = (
            (total_tp + (honest_instances - total_fp))
            / (attacker_instances + honest_instances)
        )

        metrics_summary.append({
            "attack_type": attack_type,
            "baseline_final_acc_%": round(baseline_hist["accuracy"][-1], 2),
            "triage_final_acc_%": round(triage_hist["accuracy"][-1], 2),
            "detection_recall": round(detection_recall, 3),
            "false_positive_rate": round(false_positive_rate, 3),
            "detection_accuracy": round(detection_accuracy, 3),
            "avg_round_time_baseline_s": round(float(np.mean(baseline_hist["round_time"])), 3),
            "avg_round_time_triage_s": round(float(np.mean(triage_hist["round_time"])), 3),
        })

    plot_combined(all_results)
    save_metrics_table(metrics_summary)
    save_results_json(all_results, metrics_summary, ATTACKER_IDS)

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for row in metrics_summary:
        print(row)
    print("\nAll experiments complete. Results saved to the results/ folder.")


if __name__ == "__main__":
    main()
