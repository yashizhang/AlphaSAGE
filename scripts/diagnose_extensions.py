"""Measure pool diversity, factor quality, and method-specific mechanisms."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from alphagen.data.expression import Feature, Ref
from alphagen.utils.correlation import batch_pearsonr, batch_spearmanr
from alphagen_qlib.stock_data import FeatureType, StockData
from alpha_gfn.interaction import moments, negative_mse, normalized, training_blocks
from alpha_gfn.novelty import residual_fraction
from alpha_gfn.pairs import evaluate_subset
from run_adaptive_combination import load_alpha_pool
from mine_extensions import CONFIG, CONTINUATION, ROOT, write_json


class Panel:
    def __init__(self, market, provider, start, end, horizon, device):
        self.data = StockData(market, start, end, qlib_path=str(provider), device=device)
        self.data.df_bak = None
        self.device = device
        self.period = slice(0, 1 - horizon)
        close = Feature(FeatureType.CLOSE)
        self.raw = (Ref(close, -horizon) / close - 1).evaluate(self.data, self.period)
        self.target = normalized(self.raw)
        self.values = {}
        self.ranks = {}

    def exposures(self, names):
        new = list(dict.fromkeys(name for name in names if name not in self.values))
        expressions, _ = load_alpha_pool({"exprs": new, "weights": []})
        for name, expr in zip(new, expressions):
            raw = expr.evaluate(self.data, self.period)
            finite = raw.isfinite()
            varies = raw.masked_fill(~finite, -torch.inf).amax(1) > raw.masked_fill(~finite, torch.inf).amin(1)
            self.values[name] = normalized(raw).masked_fill_(~varies[:, None], 0)
        return [self.values[name] for name in names]

    def factor_ranks(self, names):
        values = self.exposures(names)
        for name, value in zip(names, values):
            if name not in self.ranks:
                ic = batch_spearmanr(value, self.raw).nan_to_num(nan=0.0)
                mean, std = ic.mean().item(), ic.std().item()
                self.ranks[name] = (mean, mean / std if std > 1e-6 else 0.0)
        return {name: self.ranks[name] for name in names}

    def covariance(self, names, days=slice(None)):
        observed = self.raw[days].isfinite()
        panel = torch.stack([x[days][observed] for x in self.exposures(names)], dim=1)
        return moments(panel, self.target[days][observed])


def pool_diversity(values):
    if not values:
        return dict(effective_rank=0, condition_number=None, mean_abs_pairwise=None)
    factors = torch.stack(values, dim=-1)
    flat = factors.flatten(0, 1).double()
    gram = flat.T @ flat / len(flat)
    sing = torch.linalg.eigvalsh(gram).clamp_min(0).sqrt()
    probs = sing[sing > 0] / sing.sum()
    rank = (-(probs * probs.log()).sum()).exp().item()
    condition = (sing[-1] / sing[0]).item() if sing[0] > 1e-10 else None

    centered = factors - factors.mean(dim=1, keepdim=True)
    std = (centered.square().mean(dim=1)).sqrt()
    covariance = centered.transpose(1, 2) @ centered / centered.shape[1]
    strong = std > 1e-3
    denominator = std[:, :, None] * std[:, None, :]
    covariance /= denominator.masked_fill(~(strong[:, :, None] & strong[:, None, :]), 1)
    above = torch.triu_indices(len(values), len(values), offset=1, device=flat.device)
    mean_abs = covariance.mean(dim=0)[above[0], above[1]].abs().mean().item() if len(values) > 1 else None
    return dict(effective_rank=rank, condition_number=condition, mean_abs_pairwise=mean_abs)


def span_diagnostics(rows, final_names, train, settings):
    kept = [row for row in rows if row["admitted"]]
    names = list(dict.fromkeys(row["expr"] for row in kept))
    if not names:
        return dict(admitted=[], in_span_example=None)
    fit_days, score_days = training_blocks(len(train.raw), settings["label_days"])
    train_fit, train_score = (train.covariance(names, days) for days in [fit_days, score_days])
    key = {name: i for i, name in enumerate(names)}
    prior, diagnostics = [], []
    for attempt, row in enumerate(rows, 1):
        if not row["admitted"]:
            continue
        name = row["expr"]
        index = torch.tensor([key[f["expr"]] for f in prior], dtype=torch.long, device=train.device)
        new_index = torch.cat((index, index.new_tensor([key[name]])))
        prior_utility = evaluate_subset(train_fit, train_score, index, settings["pair_ridge"])[0]
        new_utility = evaluate_subset(train_fit, train_score, new_index, settings["pair_ridge"])[0]
        diagnostics.append(dict(attempt=attempt, expr=name, novelty=row["span_novelty"],
                                pairwise=row["max_correlation"], delta=(new_utility - prior_utility).item()))
        if len(prior) < settings["pool_capacity"]:
            prior.append(row)
        else:
            worst = min(range(len(prior)), key=lambda i: abs(prior[i]["ic"]))
            prior[worst] = row
    if [row["expr"] for row in prior] != final_names:
        raise AssertionError("Reconstructed M4 admissions differ from the saved pool")

    # Construct a vector in the actual factor span with equal absolute inner products
    # against the unit-norm columns of the mined panel.
    factors = torch.stack([x.flatten() for x in train.exposures(final_names)], dim=1).double()
    units = factors / factors.norm(dim=0, keepdim=True)
    gram = units.T @ units
    direction = (1 - 2 * (torch.arange(len(final_names), device=train.device) % 2)).double()
    weights = torch.linalg.solve(gram + 1e-10 * torch.eye(len(gram), device=gram.device), direction)
    z = units @ weights
    z = z / z.norm()
    signed_dots = units.T @ z
    rectangular = z.reshape(train.raw.shape).float()
    daily_pairwise = max(abs(batch_pearsonr(v, rectangular).mean().item()) for v in train.exposures(final_names))
    example = dict(flat_max_abs_correlation=signed_dots.abs().max().item(),
                   daily_max_abs_correlation=daily_pairwise,
                   residual=residual_fraction(gram, signed_dots, z @ z, settings["span_ridge"]),
                   factors=len(final_names))
    return dict(admitted=diagnostics, in_span_example=example)


def pair_diagnostics(history, validation):
    scored = [row for row in history if "joint" in row]
    positives = [row for row in scored if "ridge_weights" in row]
    admitted = [row for row in history if row["admitted"]]
    lookup = {row["attempt"]: row for row in history}
    names = list(dict.fromkeys(name for row in positives
                               for p in [row["attempt"], *row["reference"]]
                               for name in [lookup[p]["f"], lookup[p]["g"]]))
    persistence = []
    if names:
        gram, cross, energy = validation.covariance(names)
        key = {name: i for i, name in enumerate(names)}
        for row in positives:
            base = [key[lookup[p][leg]] for p in row["reference"] for leg in ("f", "g")]
            f, g = key[row["f"]], key[row["g"]]
            utilities = []
            subsets = [base, [*base, f], [*base, g], [*base, f, g]]
            for indices, weights in zip(subsets, row["ridge_weights"]):
                index = torch.tensor(indices, device=validation.device, dtype=torch.long)
                coef = torch.tensor(weights, device=validation.device, dtype=torch.float64)
                utilities.append(negative_mse(coef, gram[index[:, None], index], cross[index], energy).item())
            u0, uf, ug, ufg = utilities
            persistence.append(dict(attempt=row["attempt"], f=row["f"], g=row["g"],
                                    training_joint=row["joint"], training_interaction=row["interaction"],
                                    validation_joint=ufg - u0, validation_interaction=ufg - uf - ug + u0,
                                    pair_correlation=row["pair_correlation"], admitted=row["admitted"]))
    return dict(count=len(history), valid=sum(r["valid"] for r in history), scored=len(scored),
                admitted=len(admitted), admitted_baseline_rejected=sum(r["baseline_pair_fails"] for r in admitted),
                training_positive=len(positives), persistence=persistence,
                validation_positive=sum(r["validation_joint"] > 0 and r["validation_interaction"] > 0
                                        for r in persistence))


def analyze(method, folder, train, validation, settings):
    budget = settings["formula_budget"]
    rows = json.loads((folder / "candidates.json").read_text())
    pool = json.loads((folder / f"pool_{budget}.json").read_text())
    mining = json.loads((folder / f"mining_{budget}.json").read_text())
    names = pool["exprs"]
    signed_ics = {row["expr"]: row["ic"] for row in rows if row["valid"]}
    train_ranks = train.factor_ranks(names)
    val_ranks = validation.factor_ranks(names)
    factors = []
    for name in names:
        train_rank = train_ranks[name][0]
        val_rank, val_ir = val_ranks[name]
        sign = np.sign(train_rank).item()
        factors.append(dict(expr=name, train_ic=signed_ics[name], train_rank_ic=train_rank,
                            val_rank_ic=val_rank, val_rank_icir=val_ir,
                            oriented_val_rank_ic=sign * val_rank,
                            train_val_rankic_gap=abs(train_rank) - sign * val_rank))

    best = 0
    discovery = []
    for i, row in enumerate(rows, 1):
        if row["valid"]:
            best = max(best, abs(row["ic"]))
        discovery.append(best)
    valid = [row for row in rows if row["valid"]]
    sign_reversals = sum(min(r["block_ics"]) < 0 < max(r["block_ics"]) for r in valid)
    result = dict(factors=factors, mining=mining, diversity=pool_diversity(train.exposures(names)),
                  sign_reversals=sign_reversals, best_abs_ic=discovery,
                  mean_valid_tokens=float(np.mean([r["tokens"] for r in valid])) if valid else None)
    if method in {"B0", "M1"}:
        generated_ranks = train.factor_ranks(list(signed_ics))
        weak = [r for r in valid if abs(r["ic"]) < 0.015]
        result["quality"] = dict(generated_ranks={expr: summary[0] for expr, summary in generated_ranks.items()},
                                 high_aux_weak_count=sum(r["auxiliary"] > 0.10 for r in weak),
                                 weak_count=len(weak), raw_aux_threshold=0.10, ic_threshold=0.015)
    if method == "M4":
        result["span"] = span_diagnostics(rows, names, train, settings)
    if method == "M5":
        result["pairs"] = pair_diagnostics(json.loads((folder / "pairs.json").read_text()), validation)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market")
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--continuation", action="store_true")
    parser.add_argument("--data", type=Path, default=ROOT.parent / "market-data")
    args = parser.parse_args()
    settings = json.loads(CONFIG.read_text())
    root = "extensions"
    if args.continuation:
        settings.update(json.loads(CONTINUATION.read_text()))
        root = "extensions-10000"
    methods = args.methods or list(settings["methods"])
    spec = settings["markets"][args.market]
    provider = (args.data / spec["provider"]).resolve()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    horizon = settings["label_days"]
    train = Panel(args.market, provider, spec["start"], settings["mining_end"], horizon, device)
    year = settings["combiner_train_end_year"] + 1
    validation = Panel(args.market, provider, f"{year}-01-01", f"{year}-12-31", horizon, device)
    for method in methods:
        folder = ROOT / "checkpoints" / root / args.market / method
        out = ROOT / "results" / root / args.market / method
        out.mkdir(parents=True, exist_ok=True)
        result = analyze(method, folder, train, validation, settings)
        write_json(out / "diagnostics.json", result)
        print(f"{method}: {len(result['factors'])} pool factors, {result['diversity']}", flush=True)


if __name__ == "__main__":
    main()
