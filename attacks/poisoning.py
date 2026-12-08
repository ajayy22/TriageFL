"""
The three ways a malicious client can poison its update before sending
it to the server. Each one targets a different property of the update,
which is why the defence in defense/triage.py checks three different
things instead of just one.
"""
import sys
sys.path.append('..')

import torch

from config import *


def apply_attack(model_update, attack_type=ATTACK_TYPE):
    if attack_type == "label_flip":
        return label_flip(model_update)
    elif attack_type == "scaling":
        return scaling(model_update)
    elif attack_type == "noise":
        return noise(model_update)
    return model_update


def label_flip(update):
    """Negate every value in the update. Same magnitude, opposite
    direction - pushes the global model the wrong way."""
    return {key: -val.clone() for key, val in update.items()}


def scaling(update):
    """Multiply the whole update by 5x. Same direction, much bigger
    magnitude - tries to dominate the average."""
    return {key: val.clone() * 5.0 for key, val in update.items()}


def noise(update):
    """Add random Gaussian noise on top of the honest update. No
    consistent direction and no consistent magnitude - just corrupts
    the signal."""
    return {key: val.clone() + torch.randn_like(val) * 0.5 for key, val in update.items()}
