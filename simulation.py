"""
The actual round-by-round federated learning loop, shared by everything
else in this project. main.py's batch experiments, app.py's live
dashboard, and run_full_sweep.py's evaluation sweep all call into this
one file rather than each having their own copy of the loop - so a fix
or change here applies everywhere at once, and the dashboard's "Run
Experiment" button is guaranteed to behave the same as the batch script.
"""
import random
import time

import numpy as np
import torch

from config import NUM_CLIENTS, NUM_ROUNDS
from client.client import SimpleCNN, HospitalClient
from server.aggregator import Aggregator
from defense.triage import TriageFL
from defense.baselines import krum, trimmed_mean
import client.client as client_module
import defense.triage as triage_module


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def set_attack_type(attack_type):
    # HospitalClient.train() reads ATTACK_TYPE off client.client's own
    # module namespace (it got bound there via `from config import *`),
    # not off config.py directly - so that's where we need to patch it
    # for a change to actually take effect.
    client_module.ATTACK_TYPE = attack_type


def set_defense_thresholds(cosine_threshold=None, variance_threshold=None, num_attackers=None):
    """Same idea as set_attack_type above - TriageFL's thresholds are
    read from defense.triage's module namespace, so the dashboard's
    threshold sliders need to patch them there to have any effect."""
    if cosine_threshold is not None:
        triage_module.COSINE_THRESHOLD = cosine_threshold
    if variance_threshold is not None:
        triage_module.VARIANCE_THRESHOLD = variance_threshold
    if num_attackers is not None:
        triage_module.NUM_ATTACKERS = num_attackers


def evaluate(model, weights, test_loader, device):
    model.load_state_dict(weights)
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            pred = model(data).argmax(dim=1)
            correct += (pred == target).sum().item()
            total += target.size(0)
    return 100.0 * correct / total


def run_simulation_gen(loaders, test_loader, init_weights, attacker_ids, use_defense, seed,
                        num_rounds=NUM_ROUNDS):
    """Generator version - yields (round_number, tag, history) after
    every single round, with history updated in place. app.py uses this
    directly so it can stream progress to the browser round by round
    instead of waiting for the whole thing to finish."""
    seed_everything(seed)
    device = torch.device("cpu")

    clients = [
        HospitalClient(i, loaders[i], is_attacker=(i in attacker_ids))
        for i in range(NUM_CLIENTS)
    ]
    eval_model = SimpleCNN().to(device)
    aggregator = Aggregator(eval_model)
    aggregator.set_weights(init_weights)
    triage = TriageFL() if use_defense else None

    history = {
        "accuracy": [], "tp": [], "fp": [], "fn": [], "flagged": [], "round_time": [],
        "cosine_scores": [], "norms": [], "temporal_scores": [],
        "client_order": list(range(NUM_CLIENTS)),
    }
    tag = "TriageFL" if use_defense else "FedAvg-baseline"

    for rnd in range(1, num_rounds + 1):
        t0 = time.time()
        global_weights = aggregator.get_weights()

        updates, client_ids = [], []
        for client in clients:
            updates.append(client.train(global_weights))
            client_ids.append(client.client_id)

        avg_update = None
        if use_defense:
            clean_updates, clean_ids, stats = triage.filter(updates, client_ids, attacker_ids)
            history["tp"].append(stats["tp"])
            history["fp"].append(stats["fp"])
            history["fn"].append(stats["fn"])
            history["flagged"].append(list(stats["flagged"]))
            history["cosine_scores"].append(stats["cosine_scores"])
            history["norms"].append(stats["norms"])
            history["temporal_scores"].append(stats["temporal_scores"])
            if clean_updates:
                avg_update = aggregator.fedavg(clean_updates)
        else:
            avg_update = aggregator.fedavg(updates)
            history["tp"].append(0)
            history["fp"].append(0)
            history["fn"].append(len(attacker_ids))
            history["flagged"].append([])

        if avg_update is not None:
            aggregator.apply_update(avg_update)

        acc = evaluate(eval_model, aggregator.get_weights(), test_loader, device)
        history["accuracy"].append(acc)
        history["round_time"].append(time.time() - t0)

        yield rnd, tag, history


def run_simulation(loaders, test_loader, init_weights, attacker_ids, use_defense, seed,
                    num_rounds=NUM_ROUNDS):
    """Blocking version used by main.py - just runs the generator above
    to completion, printing the same per-round output, and hands back
    the final history dict."""
    history = None
    for rnd, tag, history in run_simulation_gen(
        loaders, test_loader, init_weights, attacker_ids, use_defense, seed, num_rounds
    ):
        print(f"\n===== Round {rnd}/{num_rounds} ({tag}) =====")
        print(f"  Global model test accuracy: {history['accuracy'][-1]:.2f}%  "
              f"|  round time: {history['round_time'][-1]:.2f}s")
    return history


def run_simulation_method(loaders, test_loader, init_weights, attacker_ids, method, seed,
                           num_rounds=NUM_ROUNDS, multi_krum_m=3, num_attackers_known=None):
    """
    Same idea as run_simulation() above, but picks between five
    aggregation methods instead of just FedAvg/TriageFL. Used by
    run_full_sweep.py for the full method comparison. main.py and
    app.py don't use this - they keep calling run_simulation[_gen]
    directly, so nothing about the working dashboard changes.

    method is one of:
      "fedavg"       - plain FedAvg, no defence (the vulnerable baseline)
      "triage"       - TriageFL's 3-layer filter + FedAvg
      "krum"         - Krum (Blanchard et al., 2017)
      "multi_krum"   - Multi-Krum, averaging multi_krum_m best-scoring updates
      "trimmed_mean" - coordinate-wise Trimmed Mean (Yin et al., 2018)

    tp/fp/fn/flagged get filled in for every method so they can all be
    compared on the same axis where that makes sense. For Krum, a
    "flagged" client is one that just wasn't selected that round - the
    closest thing Krum has to an explicit flag. Trimmed Mean never
    excludes a whole client, so its tp/fp/fn aren't meaningful; it's
    judged on accuracy instead.
    """
    seed_everything(seed)
    device = torch.device("cpu")
    num_attackers_known = NUM_CLIENTS if num_attackers_known is None else num_attackers_known

    clients = [
        HospitalClient(i, loaders[i], is_attacker=(i in attacker_ids))
        for i in range(NUM_CLIENTS)
    ]
    eval_model = SimpleCNN().to(device)
    aggregator = Aggregator(eval_model)
    aggregator.set_weights(init_weights)
    triage = TriageFL() if method == "triage" else None

    from config import NUM_ATTACKERS as _CFG_NUM_ATTACKERS
    n_attackers_assumed = _CFG_NUM_ATTACKERS

    history = {
        "accuracy": [], "tp": [], "fp": [], "fn": [], "flagged": [], "round_time": [],
        "method": method,
    }

    for rnd in range(1, num_rounds + 1):
        t0 = time.time()
        global_weights = aggregator.get_weights()

        updates, client_ids = [], []
        for client in clients:
            updates.append(client.train(global_weights))
            client_ids.append(client.client_id)

        avg_update = None
        if method == "fedavg":
            avg_update = aggregator.fedavg(updates)
            history["tp"].append(0)
            history["fp"].append(0)
            history["fn"].append(len(attacker_ids))
            history["flagged"].append([])

        elif method == "triage":
            clean_updates, clean_ids, stats = triage.filter(updates, client_ids, attacker_ids)
            history["tp"].append(stats["tp"])
            history["fp"].append(stats["fp"])
            history["fn"].append(stats["fn"])
            history["flagged"].append(list(stats["flagged"]))
            if clean_updates:
                avg_update = aggregator.fedavg(clean_updates)

        elif method in ("krum", "multi_krum"):
            m = 1 if method == "krum" else multi_krum_m
            avg_update, selected_ids, _stats = krum(updates, client_ids, n_attackers_assumed, multi_krum=m)
            not_selected = [cid for cid in client_ids if cid not in selected_ids]
            tp = len(set(not_selected) & set(attacker_ids))
            fp = len(set(not_selected) - set(attacker_ids))
            fn = len(set(attacker_ids) - set(not_selected))
            history["tp"].append(tp)
            history["fp"].append(fp)
            history["fn"].append(fn)
            history["flagged"].append(not_selected)

        elif method == "trimmed_mean":
            avg_update, _used_ids, _stats = trimmed_mean(updates, client_ids, n_attackers_assumed)
            history["tp"].append(0)
            history["fp"].append(0)
            history["fn"].append(len(attacker_ids))
            history["flagged"].append([])

        else:
            raise ValueError(f"Unknown method: {method!r}")

        if avg_update is not None:
            aggregator.apply_update(avg_update)

        acc = evaluate(eval_model, aggregator.get_weights(), test_loader, device)
        history["accuracy"].append(acc)
        history["round_time"].append(time.time() - t0)

    return history
