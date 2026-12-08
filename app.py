"""
Live dashboard for TriageFL, built with Gradio.

This is the interactive version of what main.py does in batch - pick an
attack type and threshold values in the browser, click Run, and watch
the defence work round by round instead of reading it off a saved PNG.

Run with:
    python app.py

Then open the local URL it prints (usually http://127.0.0.1:7860).
Everything runs on your own machine - the only thing that ever touches
the network is torchvision downloading MNIST once, and that's already
cached in data/ after the first run.
"""
import os
import json
import copy
import random
import traceback

import pandas as pd
import gradio as gr
import plotly.graph_objects as go

from config import *
from utils.data_loader import load_data, split_data, get_test_loader
from client.client import SimpleCNN
from simulation import seed_everything, set_attack_type, set_defense_thresholds, run_simulation_gen

BASE_SEED = 42
ATTACK_CHOICES = ["label_flip", "scaling", "noise"]

# Consistent dark-theme colour palette used across every chart.
COLOR_BASELINE = "#f87171"   # red   — FedAvg, no defence
COLOR_FEDGUARD = "#22d3ee"   # cyan  — TriageFL
COLOR_IMPROVE  = "#34d399"   # green — accuracy improvement
COLOR_TP       = "#22d3ee"   # cyan  — correctly detected attacker
COLOR_FN       = "#fbbf24"   # amber — missed attacker
COLOR_FP       = "#a78bfa"   # violet— honest client wrongly flagged
COLOR_TN       = "#34d399"   # green — honest client, clean
PLOT_BG        = "#111827"

# Cache MNIST + the client split once per server process - no point reloading it on every click.
_CACHE = {}


def get_data_and_setup():
    if "loaders" not in _CACHE:
        seed_everything(BASE_SEED)
        train_dataset, test_dataset = load_data()
        loaders = split_data(train_dataset)
        test_loader = get_test_loader(test_dataset)
        seed_everything(BASE_SEED)
        init_weights = copy.deepcopy(SimpleCNN().state_dict())
        _CACHE["loaders"] = loaders
        _CACHE["test_loader"] = test_loader
        _CACHE["init_weights"] = init_weights
    return _CACHE["loaders"], _CACHE["test_loader"], _CACHE["init_weights"]


# Chart and table builders. Each of these just takes a history dict
# (either from a fresh run or loaded from results/results.json) and turns
# it into something Gradio can display - a Plotly figure or a DataFrame.
def make_accuracy_fig(attack_type, baseline_hist, triage_hist):
    b_rounds = list(range(1, len(baseline_hist["accuracy"]) + 1))
    f_rounds = list(range(1, len(triage_hist["accuracy"]) + 1))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=b_rounds, y=baseline_hist["accuracy"], mode="lines+markers",
                              name="FedAvg (no defence)",
                              line=dict(color=COLOR_BASELINE, width=3), marker=dict(size=7)))
    fig.add_trace(go.Scatter(x=f_rounds, y=triage_hist["accuracy"], mode="lines+markers",
                              name="TriageFL (3-layer defence)",
                              line=dict(color=COLOR_FEDGUARD, width=3), marker=dict(size=7)))
    fig.update_layout(template="plotly_dark", paper_bgcolor=PLOT_BG, plot_bgcolor=PLOT_BG,
                       title=f"Global Model Accuracy vs Round — {attack_type} attack",
                       xaxis_title="Round", yaxis_title="Test accuracy (%)",
                       legend=dict(orientation="h", y=-0.25), margin=dict(t=60, b=60))
    return fig


def make_final_text(attack_type, attacker_ids, baseline_hist, triage_hist):
    b_final = baseline_hist["accuracy"][-1]
    f_final = triage_hist["accuracy"][-1]
    improvement = f_final - b_final
    total_tp = sum(triage_hist["tp"])
    total_fp = sum(triage_hist["fp"])
    n_rounds = len(triage_hist["accuracy"])
    n_attackers = len(attacker_ids)
    n_honest = NUM_CLIENTS - n_attackers
    attacker_instances = n_attackers * n_rounds
    honest_instances = n_honest * n_rounds
    total = attacker_instances + honest_instances
    det_acc = (total_tp + (honest_instances - total_fp)) / total if total else 0.0
    recall = total_tp / attacker_instances if attacker_instances else 0.0
    fpr = total_fp / honest_instances if honest_instances else 0.0
    return (
        f"### Final Results — {attack_type} attack\n\n"
        f"| Metric | No Defence | TriageFL |\n|---|---|---|\n"
        f"| Final global accuracy | **{b_final:.2f}%** | **{f_final:.2f}%** |\n\n"
        f"**Accuracy improvement from TriageFL: {improvement:+.2f} percentage points**\n\n"
        f"Overall detection accuracy: **{det_acc * 100:.1f}%**   |   "
        f"Detection recall: **{recall * 100:.1f}%**   |   "
        f"False positive rate: **{fpr * 100:.1f}%**\n\n"
        f"Attackers this run: hospitals {attacker_ids} ({n_attackers}/{NUM_CLIENTS})"
    )


def make_round_table(baseline_hist, triage_hist):
    n = len(triage_hist["accuracy"])
    rows = []
    for i in range(n):
        rows.append({
            "Round": i + 1,
            "Flagged Clients": ", ".join(str(c) for c in sorted(triage_hist["flagged"][i])) or "-",
            "TP": triage_hist["tp"][i],
            "FP": triage_hist["fp"][i],
            "FN": triage_hist["fn"][i],
            "TriageFL Acc %": round(triage_hist["accuracy"][i], 2),
            "No-Defence Acc %": round(baseline_hist["accuracy"][i], 2) if i < len(baseline_hist["accuracy"]) else None,
        })
    return pd.DataFrame(rows)


def make_detection_bar_fig(triage_hist, attacker_ids):
    n_attackers = len(attacker_ids)
    n_honest = NUM_CLIENTS - n_attackers
    total = n_attackers + n_honest
    rounds = list(range(1, len(triage_hist["tp"]) + 1))
    accs = []
    for i in range(len(rounds)):
        tp, fp = triage_hist["tp"][i], triage_hist["fp"][i]
        correct = tp + (n_honest - fp)
        accs.append(100.0 * correct / total if total else 0.0)
    fig = go.Figure(go.Bar(x=rounds, y=accs, marker_color=COLOR_FEDGUARD))
    fig.update_layout(template="plotly_dark", paper_bgcolor=PLOT_BG, plot_bgcolor=PLOT_BG,
                       title="TriageFL Detection Accuracy per Round",
                       xaxis_title="Round", yaxis_title="Detection accuracy (%)",
                       yaxis_range=[0, 100], margin=dict(t=60, b=40))
    return fig


def make_improvement_fig(baseline_hist, triage_hist):
    n = min(len(baseline_hist["accuracy"]), len(triage_hist["accuracy"]))
    rounds = list(range(1, n + 1))
    delta = [triage_hist["accuracy"][i] - baseline_hist["accuracy"][i] for i in range(n)]
    fig = go.Figure(go.Scatter(x=rounds, y=delta, mode="lines+markers",
                                line=dict(color=COLOR_IMPROVE, width=3), fill="tozeroy"))
    fig.update_layout(template="plotly_dark", paper_bgcolor=PLOT_BG, plot_bgcolor=PLOT_BG,
                       title="Accuracy Improvement (TriageFL − No Defence) per Round",
                       xaxis_title="Round", yaxis_title="Improvement (percentage points)",
                       margin=dict(t=60, b=40))
    return fig


def make_pie_fig(triage_hist):
    total_tp = sum(triage_hist["tp"])
    total_fp = sum(triage_hist["fp"])
    total_fn = sum(triage_hist["fn"])
    labels = ["Correctly Detected (TP)", "Missed Attackers (FN)", "False Positives (FP)"]
    values = [total_tp, total_fn, total_fp]
    colors = [COLOR_TP, COLOR_FN, COLOR_FP]
    fig = go.Figure(go.Pie(labels=labels, values=values, marker=dict(colors=colors), hole=0.45))
    fig.update_layout(template="plotly_dark", paper_bgcolor=PLOT_BG,
                       title="Detection Outcomes — All Rounds Combined", margin=dict(t=60, b=20))
    return fig


def _classify_client(cid, attacker_ids, flagged_last):
    is_attacker = cid in attacker_ids
    is_flagged = cid in flagged_last
    if is_attacker and is_flagged:
        return "TP — attacker, flagged", COLOR_TP
    if is_attacker and not is_flagged:
        return "FN — attacker, missed", COLOR_FN
    if (not is_attacker) and is_flagged:
        return "FP — honest, false alarm", COLOR_FP
    return "TN — honest, clean", COLOR_TN


def make_client_score_fig(triage_hist, attacker_ids, key, title, yaxis_title):
    scores = triage_hist[key][-1] if triage_hist.get(key) else []
    flagged_last = set(triage_hist["flagged"][-1]) if triage_hist.get("flagged") else set()
    attacker_set = set(attacker_ids)
    client_order = triage_hist.get("client_order", list(range(len(scores))))

    buckets = {}  # category -> (color, xs, ys)
    for cid, score in zip(client_order, scores):
        cat, color = _classify_client(cid, attacker_set, flagged_last)
        buckets.setdefault(cat, (color, [], []))
        buckets[cat][1].append(f"Client {cid}")
        buckets[cat][2].append(score)

    fig = go.Figure()
    for cat, (color, xs, ys) in buckets.items():
        fig.add_trace(go.Bar(x=xs, y=ys, name=cat, marker_color=color))
    fig.update_layout(template="plotly_dark", paper_bgcolor=PLOT_BG, plot_bgcolor=PLOT_BG,
                       title=title, xaxis_title="Client", yaxis_title=yaxis_title,
                       legend=dict(orientation="h", y=-0.35), margin=dict(t=60, b=80))
    return fig


def make_client_status_table(triage_hist, attacker_ids):
    attacker_set = set(attacker_ids)
    flagged_last = set(triage_hist["flagged"][-1]) if triage_hist.get("flagged") else set()
    rows = []
    for cid in range(NUM_CLIENTS):
        cat, _ = _classify_client(cid, attacker_set, flagged_last)
        rows.append({
            "Client": f"Hospital {cid}",
            "True Role": "Attacker" if cid in attacker_set else "Honest",
            "Flagged Last Round": "Yes" if cid in flagged_last else "No",
            "Outcome": cat,
        })
    return pd.DataFrame(rows)


def build_all_outputs(attack_type, attacker_ids, baseline_hist, triage_hist):
    return (
        make_accuracy_fig(attack_type, baseline_hist, triage_hist),
        make_final_text(attack_type, attacker_ids, baseline_hist, triage_hist),
        make_round_table(baseline_hist, triage_hist),
        make_detection_bar_fig(triage_hist, attacker_ids),
        make_improvement_fig(baseline_hist, triage_hist),
        make_pie_fig(triage_hist),
        make_client_score_fig(triage_hist, attacker_ids, "cosine_scores",
                               "Layer 1 — Cosine Similarity (last round)", "Similarity to trimmed-mean direction"),
        make_client_score_fig(triage_hist, attacker_ids, "norms",
                               "Layer 2 — Update L2 Norm (last round)", "L2 norm of update"),
        make_client_score_fig(triage_hist, attacker_ids, "temporal_scores",
                               "Layer 3 — Temporal Anomaly Score (last round)", "Deviation from client's own history"),
        make_client_status_table(triage_hist, attacker_ids),
    )


N_OUTPUTS = 10  # everything build_all_outputs returns, i.e. all outputs except the progress log


def _empty_state(message):
    # 1 progress message + 10 outputs (matches N_OUTPUTS / build_all_outputs exactly):
    # accuracy_fig, final_text, round_table, detection_bar, improvement_line, pie,
    # cosine_bar, variance_bar, temporal_bar, client_status_table
    return (
        message, None, "Run an experiment to see results here.", pd.DataFrame(),
        None, None, None, None, None, None, pd.DataFrame(),
    )


# The generator behind the "Run" button. Yields a progress update after
# every round, and the last yield carries the finished charts.
def run_experiment_live(attack_type, num_attackers, num_rounds, cosine_threshold, variance_threshold):
    try:
        num_attackers = int(num_attackers)
        num_rounds = int(num_rounds)

        loaders, test_loader, init_weights = get_data_and_setup()

        picker = random.Random()
        attacker_ids = sorted(picker.sample(range(NUM_CLIENTS), num_attackers))
        run_seed = picker.randint(0, 10_000_000)

        set_attack_type(attack_type)
        set_defense_thresholds(cosine_threshold, variance_threshold, num_attackers)

        log = [
            f"Attack type: {attack_type}",
            f"Attackers ({num_attackers}/{NUM_CLIENTS}): hospitals {attacker_ids}",
            f"Rounds: {num_rounds}  |  Cosine threshold: {cosine_threshold}  |  Variance threshold: {variance_threshold}",
            "",
            "Loading MNIST + splitting across 10 hospitals (cached after first run)...",
            "Starting FedAvg baseline (no defence)...",
        ]
        yield ("\n".join(log), *([gr.update()] * N_OUTPUTS))

        baseline_hist = None
        for rnd, tag, hist in run_simulation_gen(loaders, test_loader, init_weights, attacker_ids,
                                                  False, run_seed, num_rounds):
            baseline_hist = hist
            log.append(f"[No Defence] Round {rnd}/{num_rounds} — global accuracy {hist['accuracy'][-1]:.2f}%")
            yield ("\n".join(log), *([gr.update()] * N_OUTPUTS))

        log.append("")
        log.append("Starting TriageFL (3-layer defence)...")
        yield ("\n".join(log), *([gr.update()] * N_OUTPUTS))

        triage_hist = None
        for rnd, tag, hist in run_simulation_gen(loaders, test_loader, init_weights, attacker_ids,
                                                  True, run_seed, num_rounds):
            triage_hist = hist
            flagged = sorted(hist["flagged"][-1])
            log.append(
                f"[TriageFL] Round {rnd}/{num_rounds} — accuracy {hist['accuracy'][-1]:.2f}% "
                f"| flagged {flagged} | TP {hist['tp'][-1]} FP {hist['fp'][-1]} FN {hist['fn'][-1]}"
            )
            yield ("\n".join(log), *([gr.update()] * N_OUTPUTS))

        log.append("")
        log.append(f"Done. Final accuracy — No Defence: {baseline_hist['accuracy'][-1]:.2f}%  "
                    f"|  TriageFL: {triage_hist['accuracy'][-1]:.2f}%")

        outputs = build_all_outputs(attack_type, attacker_ids, baseline_hist, triage_hist)
        yield ("\n".join(log), *outputs)

    except Exception as exc:  # pragma: no cover - defensive UI guard
        err = (
            "Something went wrong while running the experiment.\n\n"
            f"{type(exc).__name__}: {exc}\n\n"
            "Details:\n" + traceback.format_exc()
        )
        yield (err, *([gr.update()] * N_OUTPUTS))


# If results/results.json already exists (main.py writes it), load it on
# startup so the dashboard opens with real charts instead of a blank page.
def load_static_results_outputs():
    path = os.path.join(RESULTS_DIR, "results.json")
    if not os.path.exists(path):
        return _empty_state(
            "No saved results yet. Click **Run TriageFL Experiment** below to generate real results, "
            "or run `python main.py` first to populate results/results.json."
        )
    try:
        with open(path) as f:
            data = json.load(f)
        results = data.get("results", {})
        attack_type = "scaling" if "scaling" in results else next(iter(results), None)
        if attack_type is None:
            return _empty_state("results.json has no experiment data yet — click Run to generate some.")
        r = results[attack_type]
        baseline_hist, triage_hist = r["baseline"], r["triage"]
        attacker_ids = data.get("attacker_ids", [0, 1])
        log = (
            f"Loaded saved results from results/results.json (generated {data.get('generated_at', 'unknown time')}).\n"
            f"Showing the '{attack_type}' attack run — attackers: hospitals {attacker_ids}.\n"
            f"Run a fresh experiment above any time to replace this with a new live run."
        )
        return (log, *build_all_outputs(attack_type, attacker_ids, baseline_hist, triage_hist))
    except Exception as exc:
        return _empty_state(f"Could not load results.json ({exc}). Click Run to generate fresh results.")


# Text for the About tab.
ABOUT_MD = """
## What is TriageFL?

Federated Learning lets **10 hospitals** collaboratively train a diagnostic CNN on medical-imaging-style
data (MNIST as a stand-in) **without ever sharing patient data** — each hospital trains locally for a
couple of epochs and sends only its model *weight update* to a central server for averaging (FedAvg).

The problem: some of those "hospitals" can be malicious, deliberately sending **poisoned updates** to
corrupt the shared global model. TriageFL is a **3-layer defence pipeline** that inspects every update
*before* aggregation, flags poisoned ones using three independent statistical signals, and aggregates only
the clean ones — so the global model stays accurate even under active attack.

## Attacks Modelled

- **Label Flip** — negates all gradients, pointing the update in exactly the wrong direction.
- **Scaling** — multiplies the update by 5×, letting one client's contribution dominate the average.
- **Random Noise** — injects large random perturbations into the update, corrupting convergence.

## The Three Defence Layers

**Layer 1 — Cosine Similarity Filter.** Every client's update is compared, by cosine similarity, against a
*trimmed-mean* reference direction (the most extreme values per coordinate are excluded before averaging,
so attackers can't drag the reference toward themselves). A client is flagged when its similarity is a
statistical low outlier for that round — robust to the fact that honest-client similarity naturally drifts
as training converges, which a fixed cutoff can't handle.

**Layer 2 — Variance / Magnitude Filter.** The L2 norm of every update is compared against that round's
median norm using a robust (MAD-based) z-score. Scaling attacks inflate the update's magnitude well past
this bound. No server-side data is needed — only the submitted updates themselves.

**Layer 3 — Temporal Behaviour Scoring.** Each client's update-norm history over the last 3 rounds is
tracked, and a fresh update is scored by how far it deviates from that client's own recent pattern —
catching stealthy attackers who behave normally at first and shift later.

A client that fails **any** layer is excluded from that round's FedAvg aggregation.

## Research Novelty

- First framework to combine cosine-similarity, variance/magnitude, and temporal-behaviour detection in a
  single pipeline.
- Requires **no server-side patient data** at any point — detection works purely from the geometry of the
  submitted updates.
- Validated on **healthcare medical-imaging-style** federated data (10 simulated hospitals, non-IID split).
- Detects and defends against **all three attack types simultaneously**, without attack-specific tuning.

## Model & Configuration

CNN: `Conv(1→16,3×3) → ReLU → MaxPool → Conv(16→32,3×3) → ReLU → MaxPool → FC(1568→128) → ReLU → FC(128→10)`

Default configuration (overridable from the Run Experiment tab): 10 hospitals, 2 local epochs per round,
batch size 32, SGD with learning rate 0.01.

## Guide & Student

**Guide:** Dr. Ilavendhan A, Assistant Professor Senior, SCOPE, VIT Chennai
**Student:** Ajay, M.Tech CSE (AI & ML), 2nd Year — 25MAI1020, VIT Chennai
"""

PIPELINE_HTML = """
<div style="display:flex;align-items:center;justify-content:center;flex-wrap:wrap;gap:6px;
            padding:28px 10px;font-family:ui-sans-serif,system-ui,sans-serif;">
  <div style="background:#0f172a;border:1px solid #1e293b;border-radius:10px;padding:14px 16px;
              color:#22d3ee;text-align:center;min-width:120px;">10 Hospitals<br><span style="color:#94a3b8;font-size:12px;">local training</span></div>
  <div style="color:#475569;font-size:22px;">&#8594;</div>
  <div style="background:#0f172a;border:1px solid #1e293b;border-radius:10px;padding:14px 16px;
              color:#e2e8f0;text-align:center;min-width:120px;">Weight Updates<br><span style="color:#94a3b8;font-size:12px;">sent to server</span></div>
  <div style="color:#475569;font-size:22px;">&#8594;</div>
  <div style="background:#1e1b4b;border:1px solid #312e81;border-radius:10px;padding:14px 16px;
              color:#a78bfa;text-align:center;min-width:120px;">Layer 1<br><span style="color:#c4b5fd;font-size:12px;">Cosine Similarity</span></div>
  <div style="color:#475569;font-size:22px;">&#8594;</div>
  <div style="background:#1e1b4b;border:1px solid #312e81;border-radius:10px;padding:14px 16px;
              color:#a78bfa;text-align:center;min-width:120px;">Layer 2<br><span style="color:#c4b5fd;font-size:12px;">Variance / Magnitude</span></div>
  <div style="color:#475569;font-size:22px;">&#8594;</div>
  <div style="background:#1e1b4b;border:1px solid #312e81;border-radius:10px;padding:14px 16px;
              color:#a78bfa;text-align:center;min-width:120px;">Layer 3<br><span style="color:#c4b5fd;font-size:12px;">Temporal Scoring</span></div>
  <div style="color:#475569;font-size:22px;">&#8594;</div>
  <div style="background:#052e2b;border:1px solid #065f46;border-radius:10px;padding:14px 16px;
              color:#34d399;text-align:center;min-width:120px;">Clean Updates<br><span style="color:#6ee7b7;font-size:12px;">only</span></div>
  <div style="color:#475569;font-size:22px;">&#8594;</div>
  <div style="background:#052e2b;border:1px solid #065f46;border-radius:10px;padding:14px 16px;
              color:#34d399;text-align:center;min-width:120px;">FedAvg<br><span style="color:#6ee7b7;font-size:12px;">aggregation</span></div>
  <div style="color:#475569;font-size:22px;">&#8594;</div>
  <div style="background:#0f172a;border:1px solid #1e293b;border-radius:10px;padding:14px 16px;
              color:#22d3ee;text-align:center;min-width:120px;">Updated<br><span style="color:#94a3b8;font-size:12px;">Global Model</span></div>
</div>
"""

CUSTOM_CSS = """
.gradio-container {max-width: 1440px !important; margin: 0 auto !important;}
footer {display: none !important;}
"""

DARK_THEME = gr.themes.Base(
    primary_hue="cyan",
    secondary_hue="violet",
    neutral_hue="slate",
).set(
    body_background_fill="#0b1220",
    body_background_fill_dark="#0b1220",
    background_fill_primary="#0f172a",
    background_fill_primary_dark="#0f172a",
    background_fill_secondary="#111827",
    background_fill_secondary_dark="#111827",
    border_color_primary="#1f2937",
    block_background_fill="#111827",
    block_background_fill_dark="#111827",
    block_border_color="#1f2937",
    block_label_text_color="#94a3b8",
    body_text_color="#e2e8f0",
    body_text_color_dark="#e2e8f0",
    body_text_color_subdued="#94a3b8",
    button_primary_background_fill="#0891b2",
    button_primary_background_fill_hover="#06b6d4",
    button_primary_text_color="#ffffff",
)


# The actual page layout.
with gr.Blocks(title="TriageFL Dashboard") as demo:
    gr.Markdown(
        "# TriageFL\n"
        "### Multi-Layer Defence Framework Against Model Poisoning Attacks in Federated Learning "
        "for Healthcare Applications"
    )

    with gr.Tabs():
        with gr.Tab("Run Experiment"):
            with gr.Row():
                with gr.Column(scale=1):
                    attack_dd = gr.Dropdown(ATTACK_CHOICES, value=ATTACK_TYPE, label="Attack Type")
                    attackers_slider = gr.Slider(1, 5, value=NUM_ATTACKERS, step=1,
                                                  label="Number of Attackers (out of 10 hospitals)")
                    rounds_slider = gr.Slider(5, 20, value=NUM_ROUNDS, step=1, label="Number of Rounds")
                    cosine_slider = gr.Slider(1.0, 4.0, value=COSINE_THRESHOLD, step=0.1,
                                               label="Layer 1 — Cosine Anomaly Threshold (MAD z-score)")
                    variance_slider = gr.Slider(1.0, 4.0, value=VARIANCE_THRESHOLD, step=0.1,
                                                 label="Layer 2 — Variance Anomaly Threshold (MAD z-score)")
                    run_btn = gr.Button("Run TriageFL Experiment", variant="primary", size="lg")
                with gr.Column(scale=2):
                    progress_text = gr.Textbox(label="Live Progress", lines=14, max_lines=22, interactive=False)
            accuracy_fig_comp = gr.Plot(label="Accuracy Comparison")
            final_text_comp = gr.Markdown()

        with gr.Tab("Round-by-Round Results"):
            round_table_comp = gr.Dataframe(label="Per-Round Detail", interactive=False)
            with gr.Row():
                detection_bar_comp = gr.Plot(label="Detection Accuracy per Round")
                improvement_line_comp = gr.Plot(label="Accuracy Improvement per Round")

        with gr.Tab("Detection Analysis"):
            with gr.Row():
                pie_comp = gr.Plot(label="Detection Outcomes (all rounds)")
                client_status_comp = gr.Dataframe(label="Client Status — Last Round", interactive=False)
            with gr.Row():
                cosine_bar_comp = gr.Plot(label="Layer 1 — Cosine Similarity")
                variance_bar_comp = gr.Plot(label="Layer 2 — Variance Z-Score")
                temporal_bar_comp = gr.Plot(label="Layer 3 — Temporal Anomaly")

        with gr.Tab("About TriageFL"):
            gr.HTML(PIPELINE_HTML)
            gr.Markdown(ABOUT_MD)

    outputs_list = [
        progress_text, accuracy_fig_comp, final_text_comp, round_table_comp,
        detection_bar_comp, improvement_line_comp, pie_comp,
        cosine_bar_comp, variance_bar_comp, temporal_bar_comp, client_status_comp,
    ]

    run_btn.click(
        fn=run_experiment_live,
        inputs=[attack_dd, attackers_slider, rounds_slider, cosine_slider, variance_slider],
        outputs=outputs_list,
    )

    demo.load(fn=load_static_results_outputs, outputs=outputs_list)


if __name__ == "__main__":
    demo.queue()
    demo.launch(server_name="127.0.0.1", server_port=7860, show_error=True, inbrowser=True,
                theme=DARK_THEME, css=CUSTOM_CSS)
