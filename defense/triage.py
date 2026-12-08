"""
TriageFL - the actual defence.

Three checks run on every client's update, every round:
  1. Cosine similarity  - is this update pointing the wrong way?
  2. Magnitude (L2 norm) - is this update way too big or too small?
  3. Temporal history    - is this client behaving differently from
                            its own recent rounds?

Any client flagged by ANY of the three gets excluded from that round's
average. See filter() at the bottom for how the three are combined.
"""
import sys
sys.path.append('..')

import numpy as np
import torch

from config import *


class TriageFL:

    def __init__(self):
        self.client_history = {i: [] for i in range(NUM_CLIENTS)}
        self.round_num = 0

    def flatten(self, update):
        """Turn a client's update (a dict of per-layer weight tensors)
        into one long 1-D vector, so we can compare whole updates with
        simple vector math (cosine similarity, L2 norm)."""
        return torch.cat([v.flatten() for v in update.values()]).float()

    # --- Layer 1: direction ------------------------------------------
    def layer1_cosine(self, updates, client_ids):
        """
        Flags clients whose update points in an unusual direction
        compared to the rest of the group.

        The "rest of the group" reference direction is a coordinate-wise
        trimmed mean, not a plain mean and not a plain median. Both of
        those were tried first and didn't work:
          - plain mean: a couple of large poisoned updates pull the mean
            itself toward the attack, so the attacker ends up looking
            *normal* and honest clients look like the outliers.
          - plain coordinate-wise median: robust to outliers, but in a
            ~600k-dimensional weight space the resulting vector doesn't
            point in any real client's actual direction, so cosine
            similarity comes out low for almost everyone. In testing
            this ended up flagging all 10 clients in 21 of 30 rounds,
            which just freezes the whole aggregation.
        Trimming the top/bottom NUM_ATTACKERS values per coordinate
        before averaging avoids both problems.

        Also note the threshold below is relative, not fixed. A fixed
        cutoff like "flag if similarity < 0.5" doesn't hold up as
        training progresses - every client's update naturally gets
        smaller and noisier as the model converges, so similarity
        between ALL clients (honest included) drifts down over time. So
        instead we flag whoever is a statistical outlier *within that
        round*, using the round's own median and MAD.
        """
        flat = [self.flatten(u) for u in updates]
        stacked = torch.stack(flat)
        n = stacked.shape[0]
        trim = min(NUM_ATTACKERS, (n - 1) // 2)
        sorted_vals, _ = torch.sort(stacked, dim=0)
        trimmed = sorted_vals[trim:n - trim] if trim > 0 else sorted_vals
        ref_u = trimmed.mean(dim=0)

        scores = []
        for f in flat:
            sim = torch.nn.functional.cosine_similarity(
                f.unsqueeze(0), ref_u.unsqueeze(0)).item()
            scores.append(round(sim, 3))

        median_sim = float(np.median(scores))
        mad_sim = float(np.median(np.abs(np.array(scores) - median_sim))) * 1.4826 + 1e-8

        flagged = []
        for i, sim in enumerate(scores):
            z = (median_sim - sim) / mad_sim
            if z > COSINE_THRESHOLD:
                flagged.append(client_ids[i])
        return flagged, scores

    # --- Layer 2: magnitude -------------------------------------------
    def layer2_variance(self, updates, client_ids):
        """
        Flags clients whose update is an unusually large or unusually
        small L2 norm compared to everyone else this round. Same
        median+MAD approach as layer 1, for the same reason - a couple
        of extreme values would otherwise drag a plain mean/std off
        course.
        """
        flat = [self.flatten(u) for u in updates]
        norms = [torch.norm(f).item() for f in flat]
        median_n = float(np.median(norms))
        mad_n = float(np.median(np.abs(np.array(norms) - median_n))) * 1.4826 + 1e-8

        flagged = []
        zscores = []
        for i, norm in enumerate(norms):
            z = abs(norm - median_n) / mad_n
            zscores.append(round(z, 3))
            if z > VARIANCE_THRESHOLD:
                flagged.append(client_ids[i])
        return flagged, norms, zscores

    # --- Layer 3: consistency over time --------------------------------
    def layer3_temporal(self, updates, client_ids):
        """
        Flags a client if its update this round is very different from
        ITS OWN recent rounds - independent of what everyone else is
        doing. Needs at least HISTORY_WINDOW rounds of history for a
        client before it can be scored, so early rounds just record
        history without flagging anyone on this layer yet.
        """
        flagged = []
        scores = []
        for i, (cid, update) in enumerate(zip(client_ids, updates)):
            norm = torch.norm(self.flatten(update)).item()
            history = self.client_history[cid]
            if len(history) >= HISTORY_WINDOW:
                recent = history[-HISTORY_WINDOW:]
                score = abs(norm - np.mean(recent)) / (np.std(recent) + 1e-8)
                scores.append(round(score, 3))
                if score > ANOMALY_THRESHOLD:
                    flagged.append(cid)
            else:
                scores.append(0.0)
            self.client_history[cid].append(norm)
        return flagged, scores

    # --- Combine all three ----------------------------------------------
    def filter(self, updates, client_ids, attacker_ids):
        """
        Runs all three layers and excludes anyone flagged by at least
        one of them (logical OR, not majority vote). This is deliberate:
        missing an attacker is worse than wrongly flagging an honest
        client for one round, since a missed attacker corrupts the
        global model that every hospital trains on next, whereas a
        wrongly-flagged honest client just loses one round's
        contribution and carries on fine afterwards.

        attacker_ids is only used here to compute TP/FP/FN for logging
        and evaluation - the filter itself never looks at it to decide
        who to flag.
        """
        self.round_num += 1
        print(f"\n  [TriageFL] Round {self.round_num} - checking {len(updates)} updates")

        f1, cos_scores = self.layer1_cosine(updates, client_ids)
        f2, norms, z_scores = self.layer2_variance(updates, client_ids)
        f3, temp_scores = self.layer3_temporal(updates, client_ids)

        all_flagged = set(f1) | set(f2) | set(f3)

        tp = len(all_flagged & set(attacker_ids))
        fp = len(all_flagged - set(attacker_ids))
        fn = len(set(attacker_ids) - all_flagged)

        print(f"  Layer 1 (cosine)   flagged: {f1}")
        print(f"  Layer 2 (variance) flagged: {f2}")
        print(f"  Layer 3 (temporal) flagged: {f3}")
        print(f"  Total flagged: {all_flagged}")
        print(f"  TP:{tp}  FP:{fp}  FN:{fn}")

        clean_updates = []
        clean_ids = []
        for i, cid in enumerate(client_ids):
            if cid not in all_flagged:
                clean_updates.append(updates[i])
                clean_ids.append(cid)

        stats = {
            "round": self.round_num,
            "flagged": list(all_flagged),
            "tp": tp, "fp": fp, "fn": fn,
            "cosine_scores": cos_scores,
            "norms": norms,
            "temporal_scores": temp_scores,
        }

        return clean_updates, clean_ids, stats
