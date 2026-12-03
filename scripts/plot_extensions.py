"""Build the consolidated results and publication figures from saved study runs."""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mine_extensions import CONFIG, CONTINUATION, ROOT, write_json
from verify_extensions import load


COLORS = dict(B0="#374151", M1="#6b7280", M2="#9333ea", M3="#007a78", M4="#d97706", M5="#b83266")


def save(fig, output, name):
    fig.tight_layout(pad=1.4)
    fig.savefig(output / f"{name}.png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def histories(results, runs, output, settings):
    methods = list(settings["methods"])
    budgets = settings["checkpoints"]
    by_method = {}
    for method in methods:
        history = []
        for budget in budgets:
            mining = load(runs / method / f"mining_{budget}.json")
            val = load(results / method / str(budget) / "validation/metrics.json")
            history.append(dict(attempts=budget, evaluated=mining["evaluated"],
                                elapsed_seconds=mining["elapsed_seconds"], rankic=val["ric"]))
        by_method[method] = history

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.22, "axes.axisbelow": True})
    for key, label, name in (
        ("attempts", "Fresh formula attempts", "rankic-budget"),
        ("elapsed_seconds", "Mining wall time (s)", "rankic-wall-time"),
        ("evaluated", "Symbolic expression evaluations", "rankic-evaluations"),
    ):
        fig, ax = plt.subplots(figsize=(7.3, 4.4))
        ax.set(xlabel=label, ylabel="Ensemble validation RankIC", title="CSI1000 discovery curves")
        if key == "attempts":
            ax.set_xticks(budgets)
        series = {}
        for method in methods:
            history = by_method[method]
            x = tuple(row[key] for row in history)
            y = tuple(row["rankic"] for row in history)
            series.setdefault((x, y), []).append(method)
        for (x, y), group in series.items():
            color = COLORS[group[0]]
            ax.plot(x, y, marker="o", linewidth=1.7, markersize=4, label=", ".join(group), color=color)
        ax.legend(frameon=False, ncol=2)
        save(fig, output, name)
    return by_method


def method_plots(results, runs, output):
    rows = {m: load(runs / m / "candidates.json") for m in COLORS}
    diags = {m: load(results / m / "diagnostics.json") for m in COLORS}
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4))
    for ax, method in zip(axes, ("B0", "M1")):
        valid = [r for r in rows[method] if r["valid"]]
        ax.scatter([abs(r["ic"]) for r in valid], [r["auxiliary"] for r in valid],
                   alpha=0.45, s=15, color=COLORS[method], edgecolors="none")
        ax.axvline(0.015, ls=":", color="#6b7280", linewidth=1)
        ax.axhline(0.10, ls=":", color="#6b7280", linewidth=1)
        ax.set(title=method, xlabel="Absolute mining IC", ylabel="Raw weighted auxiliary reward")
    save(fig, output, "m1-quality-auxiliary")
    fig, ax = plt.subplots(figsize=(6.7, 3.9))
    valid = [r for r in rows["M1"] if r["valid"]]
    ax.hist([[r["ic"] for r in valid], list(diags["M1"]["quality"]["generated_ranks"].values())],
            bins=np.linspace(-.16, .16, 24), density=True, alpha=.7,
            label=["Daily mean IC (valid attempts)", "Daily mean RankIC (unique formulas)"],
            color=["#566575", "#a57b4e"])
    ax.set(xlabel="Individual mining correlation", ylabel="Density", title="M1 factor quality")
    ax.legend(frameon=False)
    save(fig, output, "m1-factor-quality")

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4))
    ics = [r["block_ics"] for r in rows["M2"] if r["valid"]]
    axes[0].boxplot(np.asarray(ics), showfliers=False)
    axes[0].set(xticklabels=["Early", "Middle", "Late"], ylabel="Mean signed daily IC", title="Mining blocks")
    factors = diags["M2"]["factors"]
    a, b = [abs(f["train_rank_ic"]) for f in factors], [f["oriented_val_rank_ic"] for f in factors]
    axes[1].axhline(0, color="#9ca3af", linewidth=0.8)
    axes[1].plot([0, max(a)], [0, max(a)], ":", color="#6b7280")
    axes[1].scatter(a, b, s=20, color=COLORS["M2"], alpha=.75, edgecolors="none")
    axes[1].set(xlabel="Absolute mining RankIC", ylabel="Oriented validation RankIC", title="Final-pool factors")
    save(fig, output, "m2-temporal-stability")

    fig, axes = plt.subplots(1, 3, figsize=(11.3, 3.7))
    for method in ("B0", "M3"):
        d = diags[method]
        fresh = np.cumsum([r["evaluated"] for r in rows[method]])
        axes[0].step(fresh, d["best_abs_ic"], color=COLORS[method], label=method)
        losses = d["mining"]["losses"]
        axes[1].plot([p["attempts"] for p in losses], [p["loss"] for p in losses],
                     color=COLORS[method], label=method)
    replay = diags["M3"]["mining"]["replay"]
    for k, label, color in [("buffer_size", "Trajectories", "#374151"), ("buffer_unique", "Unique formulas", COLORS["M3"])]:
        axes[2].plot([p["attempts"] for p in replay], [p[k] for p in replay], label=label, color=color)
    axes[0].set(xlabel="Symbolic evaluations", ylabel="Best absolute mining IC")
    axes[1].set(xlabel="Fresh formula attempts", ylabel="Mean trajectory balance loss")
    axes[2].set(xlabel="Fresh formula attempts", ylabel="Replay buffer size")
    for ax in axes:
        ax.legend(frameon=False)
    save(fig, output, "m3-replay")

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4))
    valid = [r for r in rows["M4"] if r["valid"]]
    axes[0].scatter([r["max_correlation"] for r in valid], [r["span_novelty"] for r in valid],
                    s=15, alpha=0.5, color=COLORS["M4"], edgecolors="none", label="Mined candidates")
    span = diags["M4"]["span"]
    example = span["in_span_example"]
    axes[0].scatter(example["daily_max_abs_correlation"], example["residual"], marker="*", color="#243543",
                    s=120, zorder=4, label="Constructed from mined pool")
    axes[0].set(xlabel="Maximum absolute pairwise correlation", ylabel="Ridge residual fraction")
    axes[0].legend(frameon=False)
    axes[1].axhline(0, color="#9ca3af", linewidth=0.8)
    axes[1].scatter([r["novelty"] for r in span["admitted"]], [r["delta"] for r in span["admitted"]],
                    s=20, color=COLORS["M4"], alpha=.75, edgecolors="none")
    axes[1].set(xlabel="Novelty before admission", ylabel="Change in training ridge utility")
    axes[1].ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))
    save(fig, output, "m4-subspace")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1))
    pairs = [r for r in load(runs / "M5" / "pairs.json") if "joint" in r]
    labels = {"delta_f": "First factor", "delta_g": "Second factor", "joint": "Joint", "interaction": "Interaction"}
    for key, label in labels.items():
        values = np.sort([r[key] for r in pairs])
        axes[0].step(values, np.arange(1, len(values) + 1) / len(values), where="post", label=label)
    axes[0].set_xscale("symlog", linthresh=1e-5)
    axes[0].set(xlabel="Change in normalized negative MSE", ylabel="Cumulative fraction")
    axes[0].legend(frameon=False)
    persistent = diags["M5"]["pairs"]["persistence"]
    archive = load(ROOT / "results/extensions/archive-interactions.json")
    axes[1].scatter([r["training_interaction"] for r in persistent],
                    [r["validation_interaction"] for r in persistent], s=30, color=COLORS["M5"],
                    label="M5 positive pairs")
    axes[1].scatter([r["training_interaction"] for r in archive["top_pairs"]],
                    [r["validation_interaction"] for r in archive["top_pairs"]], s=18, alpha=.65,
                    color="#434e72", label="Archive top 20")
    axes[1].axhline(0, color="#9ca3af", linewidth=0.8)
    axes[1].set_xscale("log")
    axes[1].set_yscale("symlog", linthresh=1e-6)
    axes[1].set(xlabel="Mining-block interaction", ylabel="Validation interaction")
    axes[1].legend(frameon=False)
    save(fig, output, "m5-pair-interaction")


def plot_continuation(market, settings):
    settings = {**settings, **load(CONTINUATION)}
    results = ROOT / "results/extensions-10000" / market
    runs = ROOT / "checkpoints/extensions-10000" / market
    original = ROOT / "results/extensions" / market
    source_budget = settings["source_attempts"]
    budget = settings["formula_budget"]
    fig, ax = plt.subplots(figsize=(7.7, 4.5))
    ax.set(xlabel="Total fresh formula attempts", ylabel="Ensemble validation RankIC",
           title=f"{market.upper()} checkpoint continuation")
    ax.set_xticks([source_budget, *settings["checkpoints"]])
    ax.grid(alpha=0.22)
    summary = {}
    for method in settings["methods"]:
        initial = load(original / method / str(source_budget) / "validation/metrics.json")["ric"]
        history = [{"attempts": source_budget, "rankic": initial}]
        for count in settings["checkpoints"]:
            val = load(results / method / str(count) / "validation/metrics.json")
            history.append(dict(attempts=count, rankic=val["ric"]))
        ax.plot([row["attempts"] for row in history], [row["rankic"] for row in history],
                marker="o", markersize=4, linewidth=1.7, label=method, color=COLORS[method])
        summary[method] = dict(history=history, validation=val, change_since_source=val["ric"] - initial,
                               mining=load(runs / method / f"mining_{budget}.json"),
                               origin=load(runs / method / "continuation.json"))
    reference = summary["B0"]["validation"]["ric"]
    for row in summary.values():
        delta = row["validation"]["ric"] - reference
        row.update(delta_rankic=delta, relative_rankic_change=delta / abs(reference) if reference else None)
    ax.legend(frameon=False, ncol=3)
    output = ROOT / "plots" / market
    output.mkdir(parents=True, exist_ok=True)
    save(fig, output, "continuation-validation")
    write_json(results / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market")
    parser.add_argument("--continuation", action="store_true")
    args = parser.parse_args()
    settings = load(CONFIG)
    if args.continuation:
        plot_continuation(args.market, settings)
        return
    runs = ROOT / "checkpoints/extensions" / args.market
    results = ROOT / "results/extensions" / args.market
    output = ROOT / "plots" / args.market
    output.mkdir(parents=True, exist_ok=True)
    discovery = histories(results, runs, output, settings)
    method_plots(results, runs, output)
    methods = {}
    budget = settings["formula_budget"]
    for method, history in discovery.items():
        measures = results / method / str(budget)
        info = load(results / method / "diagnostics.json")
        methods[method] = dict(validation=load(measures / "validation/metrics.json"),
                               test=load(measures / "test/metrics.json"), curves=history,
                               mining=info["mining"], diversity=info["diversity"],
                               mean_valid_tokens=info["mean_valid_tokens"])
    for entry in methods.values():
        for split in ("validation", "test"):
            reference = methods["B0"][split]["ric"]
            delta = entry[split]["ric"] - reference
            entry[split].update(delta_rankic=delta, relative_rankic_change=delta / abs(reference))
    write_json(results / "summary.json", methods)


if __name__ == "__main__":
    main()
