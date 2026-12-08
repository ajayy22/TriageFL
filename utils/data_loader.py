"""
Loads MNIST and splits it across the simulated hospitals.

The split is the important part here - see split_data() below.
"""
import sys
sys.path.append('..')

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from config import *


def load_data():
    """Download (if needed) and load the MNIST train/test sets."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train = datasets.MNIST(DATA_DIR, train=True, download=True, transform=transform)
    test = datasets.MNIST(DATA_DIR, train=False, download=True, transform=transform)
    return train, test


def split_data(train_dataset, alpha=None, min_samples_per_client=50, max_retries=10):
    """
    Split the training set across NUM_CLIENTS hospitals so each one gets
    an uneven mix of digits, instead of a plain random even split.

    How it works: for each digit class, draw a proportion vector from a
    Dirichlet(alpha) distribution over the hospitals, then hand that
    class's images out according to those proportions. Every hospital
    still sees every digit, just in very different amounts - e.g. one
    hospital might end up with 40% of its images being a "7" and almost
    no "1"s. This is the standard way non-IID data is simulated in FL
    research (see Hsu, Qi & Brown, 2019), and it's meant to stand in for
    real hospitals seeing different patient populations.

    alpha controls how skewed the split is. Low alpha = hospitals get
    dominated by one or two digits. High alpha approaches an even split.
    The project default (NON_IID_ALPHA in config.py) is 0.5, which is a
    moderate skew.

    NOTE: with a small alpha it's possible, by bad luck, for a hospital
    to get almost no data at all. The retry loop below just re-draws the
    whole partition if that happens, up to max_retries times, so no
    client starts training on close to nothing.
    """
    if alpha is None:
        alpha = NON_IID_ALPHA

    labels = np.array(train_dataset.targets)
    num_classes = NUM_CLASSES

    for attempt in range(max_retries):
        client_indices = [[] for _ in range(NUM_CLIENTS)]

        for c in range(num_classes):
            class_idx = np.where(labels == c)[0]
            np.random.shuffle(class_idx)

            proportions = np.random.dirichlet(alpha=np.repeat(alpha, NUM_CLIENTS))
            cut_points = (np.cumsum(proportions) * len(class_idx)).astype(int)[:-1]
            class_splits = np.split(class_idx, cut_points)

            for client_id, idx in enumerate(class_splits):
                client_indices[client_id].extend(idx.tolist())

        sizes = [len(idx) for idx in client_indices]
        if min(sizes) >= min_samples_per_client:
            break
        # otherwise: draw a fresh partition and try again

    loaders = []
    for i, idx in enumerate(client_indices):
        idx = list(idx)
        np.random.shuffle(idx)
        subset = Subset(train_dataset, idx)
        loader = DataLoader(subset, batch_size=BATCH_SIZE, shuffle=True)
        loaders.append(loader)

        # print each hospital's dominant digit so it's easy to eyeball
        # that the split is actually skewed and not secretly uniform
        class_counts = np.bincount(labels[idx], minlength=num_classes)
        dominant = int(np.argmax(class_counts))
        dom_pct = 100 * class_counts[dominant] / max(len(idx), 1)
        print(f"  Hospital {i+1}: {len(idx)} samples "
              f"(dominant digit={dominant} at {dom_pct:.0f}%)")

    return loaders


def get_test_loader(test_dataset):
    return DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
