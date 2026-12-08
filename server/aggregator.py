"""
The central server side of federated averaging. Doesn't know or care
whether any client is malicious - that filtering happens before an
update ever reaches this class (see defense/triage.py and
defense/baselines.py). This class just holds the current global
weights and knows how to average a batch of updates into them.
"""
import copy
import sys
sys.path.append('..')

import torch

from config import *


class Aggregator:

    def __init__(self, global_model):
        self.global_weights = copy.deepcopy(global_model.state_dict())

    def fedavg(self, updates):
        """Plain unweighted average of a list of update dicts."""
        avg_update = copy.deepcopy(updates[0])
        for key in avg_update:
            stacked = torch.stack([u[key].float() for u in updates], dim=0)
            avg_update[key] = stacked.mean(dim=0).to(updates[0][key].dtype)
        return avg_update

    def apply_update(self, avg_update):
        """Add the averaged update onto the current global weights.
        (Updates are stored as new-minus-old, so this is just addition.)"""
        for key in self.global_weights:
            self.global_weights[key] = self.global_weights[key] + avg_update[key]
        return self.global_weights

    def get_weights(self):
        return copy.deepcopy(self.global_weights)

    def set_weights(self, weights):
        self.global_weights = copy.deepcopy(weights)
