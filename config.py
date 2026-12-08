"""
All the knobs for the simulation live here in one place. Nothing in
this file does any work - it's just numbers that the other modules
import. If you want to change how the experiment behaves (more
hospitals, a stricter defence, a different attack), this is the file
to edit, not the ones that use these values.
"""
import os

# Federated learning setup
NUM_CLIENTS = 10        # number of simulated hospitals
NUM_ATTACKERS = 2       # how many of them are malicious
NUM_ROUNDS = 10         # communication rounds between clients and server
LOCAL_EPOCHS = 2        # local training epochs per client per round
BATCH_SIZE = 32
LEARNING_RATE = 0.01
NUM_CLASSES = 10        # MNIST digits 0-9

# Which attack the malicious clients use. One of: "label_flip", "scaling", "noise".
# main.py loops through all three itself when it runs the full comparison,
# so this default only matters if you import things and run a single
# simulation manually.
ATTACK_TYPE = "scaling"

# TriageFL threshold settings.
# Each of the three defence layers computes a per-client score every
# round, then flags anyone whose score is more than THRESHOLD median
# absolute deviations (MAD) away from that round's own median. This is
# an adaptive cutoff, not a fixed one - a plain fixed cosine-similarity
# cutoff was the first thing tried, and it stopped working a few rounds
# in once the model converged and every client's update naturally got
# noisier and less similar to each other.
COSINE_THRESHOLD = 2.0
VARIANCE_THRESHOLD = 2.0
HISTORY_WINDOW = 3
ANOMALY_THRESHOLD = 2.0

# How unevenly the MNIST data is split across hospitals.
# This controls a Dirichlet distribution used in utils/data_loader.py.
# Small alpha = each hospital ends up dominated by one or two digits
# (closer to how a real hospital's patients aren't a random sample of
# every condition). Large alpha approaches an even, IID-style split.
# 0.5 is a commonly used "moderately skewed" setting in FL papers.
NON_IID_ALPHA = 0.5

# Folder paths, resolved relative to this file so it works no matter
# where the project is checked out.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
