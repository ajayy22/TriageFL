"""
The model each hospital trains, and the client object that runs local
training for one round and hands back an update.
"""
import copy
import sys
sys.path.append('..')

import torch
import torch.nn as nn
import torch.optim as optim

from config import *
from attacks.poisoning import apply_attack


class SimpleCNN(nn.Module):
    """A small CNN for MNIST. Two conv+pool blocks, two FC layers.
    Kept deliberately small (~207k parameters) so a run with 10 clients,
    several attack types, and several defence methods still finishes in
    a reasonable time on a normal laptop CPU."""

    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, NUM_CLASSES)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(-1, 32 * 7 * 7)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class HospitalClient:
    """One simulated hospital. Trains locally for LOCAL_EPOCHS epochs
    starting from the current global weights, then returns the
    difference (new weights minus starting weights) as its update.
    If this client is marked as an attacker, the update gets poisoned
    before it's sent back."""

    def __init__(self, client_id, data_loader, is_attacker=False):
        self.client_id = client_id
        self.data_loader = data_loader
        self.is_attacker = is_attacker
        self.device = torch.device("cpu")

    def train(self, global_weights):
        model = SimpleCNN().to(self.device)
        model.load_state_dict(global_weights)
        model.train()

        initial = copy.deepcopy(model.state_dict())

        optimizer = optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=0.9)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(LOCAL_EPOCHS):
            for data, target in self.data_loader:
                data, target = data.to(self.device), target.to(self.device)
                optimizer.zero_grad()
                loss = criterion(model(data), target)
                loss.backward()
                optimizer.step()

        # the update is what changed, not the raw new weights
        update = {}
        for key in model.state_dict():
            update[key] = model.state_dict()[key] - initial[key]

        if self.is_attacker:
            update = apply_attack(update, ATTACK_TYPE)
            print(f"  [Client {self.client_id}] attacker - sent a poisoned update")
        else:
            print(f"  [Client {self.client_id}] honest - sent a clean update")

        return update
