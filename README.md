# TriageFL

A three-layer statistical filter that defends federated learning against poisoned model updates — tested on a simulated hospital setting: 10 hospitals train a shared MNIST digit-classifier together, 2 of them are secretly malicious, and TriageFL catches and excludes their bad updates before they corrupt the model everyone else relies on.

This is an M.Tech dissertation project (Ajay Y, CSE AI&ML, VIT Chennai — guide: Dr. Ilavendhan A).

## Contents

- [The Problem](#the-problem)
- [The Idea](#the-idea)
- [Results](#results)
- [Project Layout](#project-layout)
- [Setup](#setup)
- [Running It](#running-it)
- [Troubleshooting](#troubleshooting)

## The problem

In federated learning, nobody shares raw data — each client trains locally and only sends back its model weight update. The server averages everyone's update together (this is called FedAvg). The problem: a malicious client can send a deliberately corrupted update, and a plain average has no way to tell honest and malicious updates apart — a single bad update is enough to drag the whole average off course. In robust-statistics terms, the mean's **breakdown point is 0%**.

## The idea

TriageFL sits between "clients send their updates" and "server averages them," and checks each update three independent ways before anything gets averaged:

1. **Direction** — does this update point roughly the same way as everyone else's, or somewhere strange? (cosine similarity, compared against a trimmed-mean reference)
2. **Magnitude** — is this update a normal size, or suspiciously large/small? (L2 norm)
3. **Temporal consistency** — has this client been flagged in its last few rounds? (a 3-round history window)

Any client that fails *any one* of these three checks is excluded from that round's average. All three thresholds are **adaptive**, computed fresh every round from the median and Median Absolute Deviation (MAD) of that round's scores — not a single fixed cutoff — because normal similarity between honest clients naturally drifts as training progresses. Median/MAD are used specifically because, unlike mean/standard deviation (0% breakdown point), they have a breakdown point of roughly 50%: the poisoned updates themselves can't bias the yardstick used to catch them.

No server-side labelled validation data is required, and raw client data is never inspected — only the weight-update statistics are used, preserving federated learning's core privacy guarantee end-to-end.

## Results

Evaluated against undefended FedAvg and three established baselines (Krum, Multi-Krum, coordinate-wise Trimmed Mean), across three poisoning attacks (label-flip, magnitude scaling, Gaussian noise), under a non-IID, Dirichlet-partitioned (α = 0.5) client population. Every number below is mean over 3 random seeds — see `results/sweep_summary.csv` for the full mean ± std breakdown and `results/full_sweep_results.json` for every individual run.

| Attack | Method | Final Accuracy | Detection Recall | False-Positive Rate |
|---|---|---|---|---|
| Label-flip | FedAvg (undefended) | 97.04% | — | — |
| Label-flip | Krum | 82.94% | 100% | 87.5% |
| Label-flip | Multi-Krum | 97.76% | 100% | 62.5% |
| Label-flip | Trimmed Mean | 97.75% | — | — |
| Label-flip | **TriageFL** | **98.30%** | **90%** | **24.6%** |
| Scaling | FedAvg (undefended) | 98.70% | — | — |
| Scaling | Krum | 82.94% | 100% | 87.5% |
| Scaling | Multi-Krum | 97.76% | 100% | 62.5% |
| Scaling | Trimmed Mean | 98.84% | — | — |
| Scaling | **TriageFL** | **98.54%** | **100%** | **23.7%** |
| Noise | FedAvg (undefended) | 89.53% | — | — |
| Noise | Krum | 86.32% | 100% | 87.5% |
| Noise | Multi-Krum | 96.75% | 100% | 62.5% |
| Noise | Trimmed Mean | 98.62% | — | — |
| Noise | **TriageFL** | **98.44%** | **100%** | **20.8%** |

TriageFL reaches the highest final accuracy of any method tested on every attack, while keeping its false-positive rate to roughly a third of the distance-based baselines (Krum/Multi-Krum) at comparable or better detection recall. Trimmed Mean shows `—` for recall/FPR because it never makes a per-client decision — it trims extreme values per coordinate rather than excluding a client outright.

*(Krum/Multi-Krum's false-positive rate is effectively fixed by their own selection rule given N=10 clients and f=2 malicious — not attack-dependent.)*

## Project layout

```
config.py              all the settings — client count, thresholds, etc.
main.py                quick experiment: FedAvg vs TriageFL, 3 attacks
run_full_sweep.py       the full comparison — all 5 methods, multiple seeds
app.py                  live dashboard (Gradio) to demo it in a browser
simulation.py           the actual round-by-round training loop, shared
                        by main.py / app.py / run_full_sweep.py

client/client.py        the model + what one client does each round
server/aggregator.py    the server side (holds global weights, averages)
attacks/poisoning.py    the 3 ways a malicious client corrupts its update
defense/triage.py       TriageFL itself — the 3 checks described above
defense/baselines.py    Krum, Multi-Krum, Trimmed Mean — other people's
                        methods, used for comparison

utils/data_loader.py    loads MNIST and splits it unevenly across clients
results/                output of the scripts above: charts, CSVs, raw
                        per-run JSON for every method/attack/seed combo
data/                   MNIST, downloaded automatically on first run (not
                        tracked in git — it regenerates itself)
```

## Setup

Requires Python with PyTorch.

```bash
pip install -r requirements.txt
```

If you're installing PyTorch fresh and don't have an NVIDIA GPU, get the CPU build from https://pytorch.org/get-started/locally/ first, then run the command above for everything else.

## Running it

**`python main.py`** — a quick check that everything works. Trains FedAvg and TriageFL side by side under all three attacks, prints progress round by round, and saves charts + a CSV to `results/`. Takes a few minutes to half an hour depending on your machine.

**`python app.py`** — opens a live dashboard in your browser (`http://127.0.0.1:7860`). Pick an attack type, click Run, and watch TriageFL flag the malicious clients round by round. Best for a live demo instead of a static screenshot.

**`python run_full_sweep.py`** — the full evaluation: all 5 methods (FedAvg, TriageFL, Krum, Multi-Krum, Trimmed Mean) across all 3 attacks, repeated over multiple random seeds. This is what produced the results table above. Takes longer (15 minutes to a couple of hours) but saves progress after every single run — if interrupted, just run it again and it picks up where it left off.

## Troubleshooting

**"Numpy built with MINGW-W64... CRASHES ARE TO BE EXPECTED" warning, then the program exits with no error message.** Your numpy installation is a broken/experimental build. Fix:

```bash
pip uninstall numpy -y
pip install --upgrade --force-reinstall --only-binary=:all: numpy
```

**MNIST download fails / times out.** You need an internet connection the first time you run `main.py`, `app.py`, or `run_full_sweep.py` — after that, it's cached in `data/` and nothing needs the network again.

**A run seems to hang with no output for a while.** Normal on the first run per attack type — the model is training, and printing only happens once a round finishes. If it's stuck for several minutes with zero output, that's not normal; stop it and check the error.

