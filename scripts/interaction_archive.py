"""Search the replication's logged candidates using training-side selection."""

import argparse
import json
import re
from pathlib import Path

import torch

from alphagen.data.expression import Feature, Ref, OutOfDataRangeError
from alphagen.utils.correlation import batch_pearsonr
from alphagen_qlib.stock_data import FeatureType, StockData
from alpha_gfn.interaction import moments, negative_mse, normalized, ridge_weights, subset, training_blocks
from run_adaptive_combination import load_alpha_pool


def archive(root):
    pools = sorted(root.glob("data/gfn_logs/pool_50/gfn_gnn_csi1000_*/pool_*.json"))
    entries = {}
    for pool in pools:
        for expr in json.loads(pool.read_text())["exprs"]:
            entries.setdefault(expr, set()).add("checkpoint")
    log = (root / "logs/train-csi1000.log").read_text()
    for source, expr in re.findall(r"\[Pool (Add|Reject|Pop)\] ([^\n\r]+)", log):
        entries.setdefault(expr.strip(), set()).add(source.lower())
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    horizon = 20
    penalty = 1e-4
    entries = archive(Path(__file__).resolve().parents[1])
    names = list(entries)
    expressions, _ = load_alpha_pool({"exprs": names, "weights": []})
    device = torch.device("cpu")
    close = Feature(FeatureType.CLOSE)
    target = Ref(close, -horizon) / close - 1
    train = StockData("csi1000", "2015-03-31", "2016-12-31", qlib_path=str(args.provider), device=device)
    raw = target.evaluate(train)[:-horizon]
    fit, score = training_blocks(len(raw), horizon)
    target_z = normalized(raw)
    fit_values, score_values, train_ic, valid = [], [], [], []
    fit_mask, score_mask = raw[fit].isfinite(), raw[score].isfinite()
    for name, expr in zip(names, expressions):
        try:
            z = normalized(expr.evaluate(train)[:-horizon])
        except OutOfDataRangeError:
            continue
        if not z.any():
            continue
        valid.append(name)
        fit_values.append(z[fit][fit_mask])
        score_values.append(z[score][score_mask])
        train_ic.append(batch_pearsonr(z, target_z).mean().item())
    fit_stats = moments(torch.stack(fit_values, dim=1), target_z[fit][fit_mask])
    score_stats = moments(torch.stack(score_values, dim=1), target_z[score][score_mask])
    del fit_values, score_values, train
    pairs = torch.combinations(torch.arange(len(valid)), r=2)
    single = torch.arange(len(valid)).unsqueeze(1)
    w_single = ridge_weights(*subset(fit_stats, single)[:2], penalty)
    w_pair = ridge_weights(*subset(fit_stats, pairs)[:2], penalty)
    train_single = negative_mse(w_single, *subset(score_stats, single)) + score_stats[2]
    train_joint = negative_mse(w_pair, *subset(score_stats, pairs)) + score_stats[2]
    train_interaction = train_joint - train_single[pairs].sum(dim=1)

    chosen = torch.where((train_joint > 0) & (train_interaction > 0))[0]
    chosen = chosen[train_interaction[chosen].argsort(descending=True)[:20]]
    validation = StockData("csi1000", "2021-01-01", "2021-12-31", qlib_path=str(args.provider), device=device)
    raw = target.evaluate(validation)[:-horizon]
    mask = raw.isfinite()
    validation_values = [normalized(expr.evaluate(validation)[:-horizon])[mask]
                         for expr in load_alpha_pool({"exprs": valid, "weights": []})[0]]
    validation_stats = moments(torch.stack(validation_values, dim=1), normalized(raw)[mask])
    val_single = negative_mse(w_single, *subset(validation_stats, single)) + validation_stats[2]
    val_joint = negative_mse(w_pair[chosen], *subset(validation_stats, pairs[chosen])) + validation_stats[2]
    val_interaction = val_joint - val_single[pairs[chosen]].sum(dim=1)

    rows = []
    for i, joint, interaction in zip(chosen.tolist(), val_joint.tolist(), val_interaction.tolist()):
        f, g = pairs[i].tolist()
        gram = fit_stats[0]
        correlation = (gram[f, g] / (gram[f, f] * gram[g, g]).sqrt()).item()
        rows.append(dict(f=valid[f], g=valid[g], sources=[sorted(entries[valid[k]]) for k in [f, g]],
                         fit_correlation=correlation, fit_weights=w_pair[i].tolist(),
                         training_ic=[train_ic[f], train_ic[g]],
                         training_delta_f=train_single[f].item(), training_delta_g=train_single[g].item(),
                         training_delta_joint=train_joint[i].item(), training_interaction=train_interaction[i].item(),
                         validation_delta_joint=joint, validation_interaction=interaction))
    result = dict(archives=len(entries), rejected_in_archive=sum("reject" in s for s in entries.values()),
                  evaluated=len(valid), pairs=len(pairs), train_positive_pairs=int(
                      ((train_joint > 0) & (train_interaction > 0)).sum()),
                  validation_positive_selected=int(((val_joint > 0) & (val_interaction > 0)).sum()),
                  label_days=horizon, penalty=penalty, top_pairs=rows)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print({k: v for k, v in result.items() if k != "top_pairs"})


if __name__ == "__main__":
    main()
