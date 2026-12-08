"""
Two established defence methods from the literature, used as baselines
to compare TriageFL against - so the paper isn't only claiming "better
than doing nothing," it's claiming "better than (or at least
competitive with) methods other researchers already published."

Both of these replace FedAvg's averaging step directly (they ARE the
aggregation rule). TriageFL is different in shape - it's a filter that
runs before an ordinary FedAvg. Worth keeping straight when writing
this up:
  - Krum / Multi-Krum: pick a subset of updates by pairwise distance,
    then use/average only that subset.
  - Trimmed Mean: keep every client, but trim per-coordinate outliers
    before averaging. Nobody gets wholesale excluded, unlike Krum and
    TriageFL.
"""
import torch
import numpy as np


def _flatten(update):
    return torch.cat([v.flatten() for v in update.values()]).float()


def krum(updates, client_ids, num_attackers, multi_krum=1):
    """
    Krum / Multi-Krum, from Blanchard, El Mhamdi, Guerraoui & Stainer,
    "Machine Learning with Adversaries: Byzantine Tolerant Gradient
    Descent" (NeurIPS 2017).

    Each client gets a score: the sum of squared distances to its
    (n - f - 2) closest neighbours, where f is the assumed number of
    malicious clients. Honest updates tend to cluster together and
    score low; an update far from everyone else scores high.

    multi_krum=1 is plain Krum: exactly one client's update is used,
    unaveraged, for the whole round. Set multi_krum=m to average the m
    lowest-scoring clients instead (Multi-Krum) - better accuracy,
    still robust as long as m <= n - f - 2.

    Returns (aggregated_update, selected_client_ids, stats).
    """
    n = len(updates)
    f = max(num_attackers, 0)
    closest_count = max(min(n - f - 2, n - 1), 1)

    flat = [_flatten(u) for u in updates]
    dist_sq = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d = torch.norm(flat[i] - flat[j]).item() ** 2
            dist_sq[i, j] = d
            dist_sq[j, i] = d

    scores = []
    for i in range(n):
        neighbour_dists = np.delete(dist_sq[i], i)
        nearest = np.sort(neighbour_dists)[:closest_count]
        scores.append(float(nearest.sum()))

    order = np.argsort(scores)
    k = max(int(multi_krum), 1)
    selected_idx = order[:k]
    selected_ids = [client_ids[i] for i in selected_idx]

    if k == 1:
        agg_update = updates[selected_idx[0]]
    else:
        agg_update = {}
        for key in updates[0]:
            stacked = torch.stack([updates[i][key].float() for i in selected_idx], dim=0)
            agg_update[key] = stacked.mean(dim=0).to(updates[0][key].dtype)

    stats = {"scores": [round(s, 3) for s in scores], "selected_ids": selected_ids}
    return agg_update, selected_ids, stats


def trimmed_mean(updates, client_ids, num_attackers):
    """
    Coordinate-wise Trimmed Mean, from Yin, Chen, Kannan & Bartlett,
    "Byzantine-Robust Distributed Learning: Towards Optimal Statistical
    Rates" (ICML 2018).

    For every single weight coordinate, independently: sort all
    clients' values at that coordinate, drop the top and bottom
    `num_attackers` of them, average the rest. Nobody is excluded
    outright the way Krum or TriageFL excludes clients - every client
    contributes to every coordinate it doesn't get trimmed out of.

    Returns (aggregated_update, client_ids, stats). client_ids here is
    just the full input list back - nobody is "selected" or "rejected"
    as a whole client the way Krum does it.
    """
    n = len(updates)
    trim = min(max(num_attackers, 0), (n - 1) // 2)
    agg_update = {}
    for key in updates[0].keys():
        stacked = torch.stack([u[key].float() for u in updates], dim=0)
        sorted_vals, _ = torch.sort(stacked, dim=0)
        trimmed = sorted_vals[trim:n - trim] if trim > 0 else sorted_vals
        agg_update[key] = trimmed.mean(dim=0).to(updates[0][key].dtype)
    stats = {"trim_count": trim}
    return agg_update, list(client_ids), stats
