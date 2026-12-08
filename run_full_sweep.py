"""
The full evaluation sweep - this is what actually produces numbers a
paper can cite.

main.py's results.json is a single run per attack type, which is fine
for a quick demo but isn't enough to claim TriageFL is genuinely better
than an alternative - one run could just be a lucky (or unlucky) seed.
This script repeats every combination across several random seeds and
reports mean +/- standard deviation, and it also runs the two
literature baselines (Krum/Multi-Krum, Trimmed Mean) alongside FedAvg
and TriageFL, so the comparison is against established methods and not
only against an undefended strawman.

Methods compared:
    fedavg        plain FedAvg, no defence (the vulnerable baseline)
    triage        TriageFL's 3-layer filter + FedAvg (this project)
    krum          Krum (Blanchard et al., NeurIPS 2017)
    multi_krum    Multi-Krum, m = MULTI_KRUM_M (same paper)
    trimmed_mean  coordinate-wise Trimmed Mean (Yin et al., ICML 2018)

All of that is crossed with the 3 attack types and however many SEEDS
are listed below, all using the SAME fixed non-IID hospital split - so
the only thing that varies run to run is training/attack randomness,
which is the thing actually being measured.

This is a long-running script. 5 methods x 3 attacks x len(SEEDS) seeds
x NUM_ROUNDS rounds adds up - expect anywhere from about 15 minutes to
a couple of hours on a laptop CPU depending on how many seeds you use.
It's safe to leave running in the background: progress prints as it
goes, and every single run is saved to results/full_sweep_results.json
immediately after it finishes. If it gets interrupted (laptop sleeps,
you close the terminal, whatever), just run it again - it checks what's
already recorded and only runs what's missing.

Run with:
    python run_full_sweep.py

Writes to results/:
    full_sweep_results.json  every run's full accuracy curve + detection stats
    sweep_summary.csv        one row per (attack_type, method): mean +/- std
    sweep_comparison.png     bar chart, all 5 methods x 3 attacks, with error bars
"""
import copy
import csv
import json
import os
import time
from collections import defaultdict

import numpy as np

from config import *
from utils.data_loader import load_data, split_data, get_test_loader
from client.client import SimpleCNN
from simulation import seed_everything, set_attack_type, run_simulation_method

ATTACK_TYPES = ["label_flip", "scaling", "noise"]
METHODS = ["fedavg", "triage", "krum", "multi_krum", "trimmed_mean"]
SEEDS = [42, 43, 44]      # add more seeds here for tighter error bars, at the cost of runtime
MULTI_KRUM_M = 3
ATTACKER_IDS = [0, 1]
DATA_SEED = 42             # keeps the hospital split identical across the whole sweep

OUT_JSON = os.path.join(RESULTS_DIR, "full_sweep_results.json")
OUT_CSV = os.path.join(RESULTS_DIR, "sweep_summary.csv")
OUT_PNG = os.path.join(RESULTS_DIR, "sweep_comparison.png")


def load_existing():
    if os.path.exists(OUT_JSON):
        with open(OUT_JSON) as f:
            return json.load(f)
    return {"runs": []}


def save(payload):
    with open(OUT_JSON, "w") as f:
        json.dump(payload, f, indent=2)


def already_done(payload, attack_type, method, seed):
    return any(
        r["attack_type"] == attack_type and r["method"] == method and r["seed"] == seed
        for r in payload["runs"]
    )


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    payload = load_existing()

    total_runs = len(ATTACK_TYPES) * len(METHODS) * len(SEEDS)
    done_runs = len(payload["runs"])
    print(f"Sweep plan: {len(ATTACK_TYPES)} attacks x {len(METHODS)} methods x "
          f"{len(SEEDS)} seeds = {total_runs} runs")
    if done_runs:
        print(f"Resuming: {done_runs} runs already recorded in {OUT_JSON}, skipping those.")

    print("Loading MNIST and building the shared non-IID hospital split...")
    seed_everything(DATA_SEED)
    train_dataset, test_dataset = load_data()
    loaders = split_data(train_dataset)
    test_loader = get_test_loader(test_dataset)

    seed_everything(DATA_SEED)
    init_weights = copy.deepcopy(SimpleCNN().state_dict())

    run_idx = done_runs
    t_start = time.time()

    for attack_type in ATTACK_TYPES:
        set_attack_type(attack_type)
        for method in METHODS:
            for seed in SEEDS:
                if already_done(payload, attack_type, method, seed):
                    continue
                run_idx += 1
                print(f"\n[{run_idx}/{total_runs}] attack={attack_type:11s} "
                      f"method={method:13s} seed={seed}  (elapsed {time.time()-t_start:.0f}s)")

                hist = run_simulation_method(
                    loaders, test_loader, init_weights, ATTACKER_IDS,
                    method=method, seed=seed, num_rounds=NUM_ROUNDS,
                    multi_krum_m=MULTI_KRUM_M,
                )

                honest_instances = (NUM_CLIENTS - len(ATTACKER_IDS)) * NUM_ROUNDS
                attacker_instances = len(ATTACKER_IDS) * NUM_ROUNDS
                total_tp = sum(hist["tp"])
                total_fp = sum(hist["fp"])

                record = {
                    "attack_type": attack_type,
                    "method": method,
                    "seed": seed,
                    "final_accuracy": hist["accuracy"][-1],
                    "min_accuracy": min(hist["accuracy"]),
                    "accuracy_curve": hist["accuracy"],
                    "detection_recall": (total_tp / attacker_instances) if attacker_instances else None,
                    "false_positive_rate": (total_fp / honest_instances) if honest_instances else None,
                    "avg_round_time_s": float(np.mean(hist["round_time"])),
                }
                payload["runs"].append(record)
                save(payload)  # write after every run, so Ctrl+C never loses progress
                print(f"    -> final_acc={record['final_accuracy']:.2f}%  "
                      f"recall={record['detection_recall']}  fpr={record['false_positive_rate']}")

    print(f"\nSweep complete in {time.time()-t_start:.0f}s. Building summary...")
    summarize(payload)


def summarize(payload):
    groups = defaultdict(list)
    for r in payload["runs"]:
        groups[(r["attack_type"], r["method"])].append(r)

    if not groups:
        print("No runs recorded yet - nothing to summarize.")
        return []

    rows = []
    for (attack_type, method), runs in sorted(groups.items()):
        accs = [r["final_accuracy"] for r in runs]
        recalls = [r["detection_recall"] for r in runs if r["detection_recall"] is not None]
        fprs = [r["false_positive_rate"] for r in runs if r["false_positive_rate"] is not None]
        rows.append({
            "attack_type": attack_type,
            "method": method,
            "n_seeds": len(runs),
            "final_acc_mean": round(float(np.mean(accs)), 2),
            "final_acc_std": round(float(np.std(accs)), 2),
            "detection_recall_mean": round(float(np.mean(recalls)), 3) if recalls else "",
            "detection_recall_std": round(float(np.std(recalls)), 3) if recalls else "",
            "fpr_mean": round(float(np.mean(fprs)), 3) if fprs else "",
            "fpr_std": round(float(np.std(fprs)), 3) if fprs else "",
        })

    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f"saved {OUT_CSV}")
    for row in rows:
        print(row)

    try:
        plot_summary(rows)
    except Exception as e:
        print(f"(chart generation skipped: {e})")

    return rows


def plot_summary(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    attack_types = sorted(set(r["attack_type"] for r in rows))
    methods = METHODS
    x = np.arange(len(attack_types))
    width = 0.8 / len(methods)

    plt.figure(figsize=(10, 6))
    for i, method in enumerate(methods):
        means, stds = [], []
        for attack_type in attack_types:
            match = [r for r in rows if r["attack_type"] == attack_type and r["method"] == method]
            means.append(match[0]["final_acc_mean"] if match else 0)
            stds.append(match[0]["final_acc_std"] if match else 0)
        plt.bar(x + i * width - 0.4 + width / 2, means, width, yerr=stds, capsize=3, label=method)

    plt.xticks(x, attack_types)
    plt.ylabel("Final round test accuracy, % (mean +/- std over seeds)")
    plt.title(f"Defence method comparison across attack types ({len(SEEDS)} seeds each)")
    plt.legend()
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=150)
    plt.close()
    print(f"saved {OUT_PNG}")


if __name__ == "__main__":
    main()
