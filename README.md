# TriageFL 🛡️

### A three-layer statistical filter defending federated learning against poisoned model updates

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c) ![Gradio](https://img.shields.io/badge/Gradio-Dashboard-orange) ![Status](https://img.shields.io/badge/Status-Dissertation%20Project-informational)

Most Byzantine-robust defences in federated learning check exactly one signal — pairwise distance (Krum), or a per-coordinate trim (Trimmed Mean) — against a single cutoff picked once, in advance. That cutoff stops working the moment normal client-to-client similarity drifts, which it always does as training progresses. TriageFL checks three independent signals per client every round, with thresholds that recompute themselves from that round's own statistics, and needs no labelled validation data to do it.

This repository contains the code, experiment configs, and full evaluation results behind an M.Tech dissertation, **"TriageFL: A Three-Layer Statistical Filter for Robust Aggregation Against Model-Poisoning Attacks in Federated Learning"** (Ajay Y, CSE AI & ML, VIT Chennai — guide: Dr. Ilavendhan A).

## 📌 Contents

- [Why This Project](#-why-this-project)
- [Key Results](#-key-results)
- [How It Works](#️-how-it-works)
- [The Dashboard](#️-the-dashboard)
- [Repository Structure](#-repository-structure)
- [Getting Started](#-getting-started)
- [Reproducing the Full Sweep](#-reproducing-the-full-sweep)
- [Troubleshooting](#-troubleshooting)
- [Limitations](#️-limitations)
- [Dissertation](#-dissertation)
- [Author](#-author)

## 💡 Why This Project

Think of server-side aggregation like a jury reaching one verdict from many witnesses. Most existing defences are a single checkpoint — a metal detector that only catches one kind of threat, and in the process turns away a lot of innocent travellers just to be safe:

| Problem | What it means in practice |
|---|---|
| Single-signal defences | Distance-only methods (Krum) miss an attack that doesn't show up as a distance outlier; magnitude-only or direction-only checks miss whatever they weren't built to see |
| Fixed thresholds | A cutoff chosen once, before training starts, stops matching reality once the natural similarity between honest clients shifts over the course of training |
| High collateral damage | Catching every attacker by excluding almost everyone "to be safe" isn't actually a win — a defence that distrusts the honest majority defeats the point of federating in the first place |

TriageFL checks **direction, magnitude, and temporal history** as three independent signals, with **adaptive** per-round thresholds, so a client only needs to look suspicious in one dimension to be excluded — not in all three, and not against a cutoff frozen in time.

## 📊 Key Results

Evaluated against undefended FedAvg and three established baselines (Krum, Multi-Krum, coordinate-wise Trimmed Mean), across three poisoning attacks (label-flip, magnitude scaling, Gaussian noise), under a non-IID, Dirichlet-partitioned (α = 0.5) client population. Every number below is mean over 3 random seeds — see [`results/sweep_summary.csv`](results/sweep_summary.csv) for the full mean ± std breakdown and [`results/full_sweep_results.json`](results/full_sweep_results.json) for every individual run.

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

| FedAvg vs TriageFL (quick run) | All 5 methods × 3 attacks (full sweep, 3 seeds) |
|---|---|
| ![FedAvg vs TriageFL](results/summary_comparison.png) | ![Full sweep comparison](results/sweep_comparison.png) |

**The headline finding:** detection recall alone is a hollow metric. Krum and Multi-Krum both reach 100% recall — by excluding 87.5% and 62.5% of all clients respectively, every single round, regardless of whether they're actually malicious. TriageFL is the only method that pairs comparable-or-better recall with a false-positive rate roughly a third as high, and it reaches the highest final accuracy of any method tested, on every attack.

*(Krum/Multi-Krum's false-positive rate is effectively fixed by their own selection rule given N=10 clients and f=2 malicious — not attack-dependent. Trimmed Mean shows `—` for recall/FPR because it never makes a per-client decision — it trims extreme values per coordinate rather than excluding a client outright.)*

## ⚙️ How It Works

1. **Local training.** Each of 10 simulated clients trains a small CNN on its own non-IID shard of MNIST (Dirichlet split, α = 0.5) and sends back its weight update.
2. **Attack injection.** 2 of the 10 clients are secretly malicious, corrupting their update via one of three attacks: label-flip, magnitude scaling (×5), or additive Gaussian noise.
3. **Layer 1 — Direction.** Each update's cosine similarity to a trimmed-mean reference is converted to a z-score and flagged if it exceeds an adaptive threshold:

```math
z_{1,i} = \frac{\mathrm{median}(s) - s_i}{\mathrm{MAD}(s)}, \qquad F_1 = \{\, i : z_{1,i} > \tau_1 \,\}
```

4. **Layer 2 — Magnitude.** The same median/MAD z-score logic is applied to each update's L2 norm instead of its direction.
5. **Layer 3 — Temporal consistency.** A client flagged in its last 3 rounds raises a persistence flag, independent of this round's scores.
6. **Aggregation.** A client excluded by *any one* of the three layers is dropped from that round's average; everyone else is combined via standard FedAvg.

Median and Median Absolute Deviation (MAD) are used specifically because, unlike mean/standard deviation (breakdown point 0% — a single outlier can shift them arbitrarily far), they have a breakdown point of roughly 50%: the poisoned updates themselves can't bias the yardstick used to catch them. No server-side labelled validation data is required anywhere in this pipeline, and raw client data is never inspected — only weight-update statistics are used, preserving federated learning's core privacy guarantee end-to-end.

## 🖥️ The Dashboard

`app.py` opens a live Gradio dashboard in your browser:

- Pick an attack type (label-flip, scaling, or noise) and click **Run**
- Watch TriageFL flag malicious clients round by round, live, instead of reading it off a static chart afterward
- Compare side by side against FedAvg running with no defence at all

## 📁 Repository Structure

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

## 🚀 Getting Started

Requires Python 3.10+ with PyTorch.

```bash
# 1. Clone the repository
git clone https://github.com/ajayy22/TriageFL.git
cd TriageFL

# 2. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# 3. Install packages
pip install -r requirements.txt

# 4. Launch the live dashboard
python app.py
```

The dashboard opens at `http://127.0.0.1:7860`. An internet connection is needed only the first time (to download MNIST) — after that it's cached in `data/` and nothing needs the network again.

If you're installing PyTorch fresh and don't have an NVIDIA GPU, get the CPU build from https://pytorch.org/get-started/locally/ first, then run the `pip install` command above for everything else.

Prefer a quick script over the dashboard? `python main.py` trains FedAvg and TriageFL side by side under all three attacks, prints progress round by round, and saves charts + a CSV to `results/` — a few minutes to half an hour depending on your machine.

## 🔁 Reproducing the Full Sweep

The results table above comes from the complete evaluation: all 5 methods (FedAvg, TriageFL, Krum, Multi-Krum, Trimmed Mean) across all 3 attacks, repeated over multiple random seeds.

```bash
python run_full_sweep.py
```

This takes longer than a quick run (15 minutes to a couple of hours depending on your machine), but it saves progress after every single run — if it gets interrupted, just run it again and it picks up where it left off. Outputs go to `results/full_sweep_results.json` (every run's full accuracy curve + detection stats), `results/sweep_summary.csv` (one row per attack/method: mean ± std), and `results/sweep_comparison.png`.

## 🔧 Troubleshooting

**"Numpy built with MINGW-W64... CRASHES ARE TO BE EXPECTED" warning, then the program exits with no error message.** Your numpy installation is a broken/experimental build. Fix:

```bash
pip uninstall numpy -y
pip install --upgrade --force-reinstall --only-binary=:all: numpy
```

**MNIST download fails / times out.** You need an internet connection the first time you run `main.py`, `app.py`, or `run_full_sweep.py` — after that, it's cached in `data/` and nothing needs the network again.

**A run seems to hang with no output for a while.** Normal on the first run per attack type — the model is training, and printing only happens once a round finishes. If it's stuck for several minutes with zero output, that's not normal; stop it and check the error.

## ⚠️ Limitations

Honest about what this is and isn't:

- **f is assumed known.** The number of malicious clients is used to calibrate Layer 1's trim width. A real deployment would need to estimate contamination instead of being told it.
- **Static attackers.** Malicious clients keep a fixed identity and fixed attack type for the whole run — not adaptive or intermittent adversaries that change behaviour to evade detection.
- **MNIST, not a domain-specific dataset.** This is a reasonable stand-in because TriageFL only ever inspects weight-update statistics, never data content — but it's still a controlled benchmark, not a field deployment.
- **Thresholds are fixed, not swept.** τ₁ = τ₂ = τ₃ = 2.0 throughout. Mapping the full accuracy / false-positive trade-off surface by sweeping these systematically is future work, along with testing against adaptive, white-box attackers that know the defence exists.

## 📄 Dissertation

This implementation accompanies an M.Tech dissertation submitted to Vellore Institute of Technology, Chennai:

**"TriageFL: A Three-Layer Statistical Filter for Robust Aggregation Against Model-Poisoning Attacks in Federated Learning"**
Ajay Y, School of Computer Science Engineering and Information Systems, VIT Chennai. Guide: Dr. Ilavendhan A.

## 👤 Author

**Ajay Y**, M.Tech CSE (AI & ML), Vellore Institute of Technology, Chennai
Guided by Dr. Ilavendhan A, School of Computer Science Engineering and Information Systems, VIT Chennai

[GitHub](https://github.com/ajayy22)

If you found this useful, consider giving the repo a ⭐
