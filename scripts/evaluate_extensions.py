"""Evaluate saved pools with the replication's expanding linear combiner."""

import argparse
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from alphagen.data.expression import Feature, Ref
from alphagen.utils.pytorch_utils import normalize_by_day
from alphagen_qlib.stock_data import FeatureType, StockData
from run_adaptive_combination import (
    chunk_batch_spearmanr, get_tensor_metrics, load_alpha_pool,
    remove_linearly_dependent_cols, remove_linearly_dependent_rows,
)
from mine_extensions import CONFIG, CONTINUATION, ROOT, write_json


def cumulative_moments(factors, target):
    grams, rhs, counts = [], [], []
    for x, y in zip(factors.split(24), target.split(24)):
        observed = y.isfinite()
        y = y.masked_fill(~observed, 0).double()
        design = torch.cat((x, observed.unsqueeze(-1)), dim=-1).double()
        design.masked_fill_(~observed.unsqueeze(-1), 0)
        transposed = design.transpose(1, 2)
        grams.append(transposed @ design)
        rhs.append((transposed @ y.unsqueeze(-1)).squeeze(-1))
        counts.append(observed.sum(dim=1))
    return [torch.cat(parts).cumsum(dim=0) for parts in (grams, rhs, counts)]


def expanding_selection(signals, target, ends, settings, slot_count):
    if signals.shape[-1] == 0:
        return [[] for _ in ends]
    rank_ic = torch.stack([
        chunk_batch_spearmanr(factor, target, chunk_size=64).nan_to_num(nan=0.0)
        for factor in signals.unbind(-1)
    ], dim=1).double()
    use = torch.tensor(ends, device=target.device) - 1
    length = (use + 1).unsqueeze(1)
    sums = rank_ic.cumsum(dim=0)[use]
    means = sums / length
    variances = (rank_ic.square().cumsum(dim=0)[use] - sums.square() / length) / (length - 1)
    ir = (means / variances.clamp_min(0).sqrt()).abs()
    passing = ((means.abs() > settings["threshold_ric"]) & (ir > settings["threshold_ricir"])).tolist()
    fallback = ir.nan_to_num(nan=-1.0).argmax(dim=1).tolist()
    return [
        [i for i, selected in enumerate(mask) if selected][:slot_count] or [best]
        for mask, best in zip(passing, fallback)
    ]


def direct_fit(factors, target, end, day, indices, grouped):
    observed = target[:end].isfinite()
    y = target[:end][observed].unsqueeze(1)
    x = factors[:end, :, indices][observed]
    to_pred = factors[day, :, indices]
    if not grouped:
        x, to_pred, _ = remove_linearly_dependent_cols(x, to_pred)
        x, y, to_pred, _ = remove_linearly_dependent_rows(x, y, to_pred)
    n, features = x.shape
    x = torch.cat((x, torch.ones((n, 1), device=x.device, dtype=x.dtype)), dim=1)
    to_pred = torch.cat((to_pred, torch.ones_like(to_pred[:, :1])), dim=1)
    if not grouped and n >= x.shape[1]:
        try:
            pred = to_pred @ torch.linalg.lstsq(x, y).solution
            if pred.isfinite().all():
                return pred[:, 0], (n, features, 0)
        except RuntimeError:
            pass
    coef = torch.linalg.lstsq(x.cpu().double(), y.cpu().double(), rcond=1e-10, driver="gelsd").solution
    pred = (to_pred.double() @ coef.to(to_pred.device)).to(to_pred.dtype)
    if not pred.isfinite().all():
        raise FloatingPointError(f"Non-finite checked prediction on day {day}")
    return pred[:, 0], (n, features, 1)


class ExpandingQR:
    """Compress the expanding regression without squaring its condition number."""

    def __init__(self, factors, target):
        self.factors, self.target = factors, target
        self.end = 0
        self.r = factors.new_empty((0, factors.shape[-1] + 2), dtype=torch.float64)

    def predict(self, end, day, indices):
        for x, y in zip(self.factors[self.end:end].split(40), self.target[self.end:end].split(40)):
            observed = y.isfinite()
            y = y[observed].unsqueeze(1)
            design = torch.cat((x[observed], torch.ones_like(y), y), dim=1).double()
            self.r = torch.linalg.qr(torch.cat((self.r, design), dim=0), mode="r").R
        self.end = end
        design = self.r[:, [*indices, self.factors.shape[-1]]].cpu()
        coef = torch.linalg.lstsq(design, self.r[:, -1:].cpu(), rcond=1e-10, driver="gelsd").solution[:, 0]
        coef = coef.to(self.factors.device)
        return (self.factors[day, :, indices].double() @ coef[:-1] + coef[-1]).float()


def adaptive_predictions(factors, target, days, settings, groups, direct=False):
    if groups:
        signals = torch.stack([
            factors[..., group["indices"]].nan_to_num(nan=0, posinf=0, neginf=0) @
            factors.new_tensor(group["screen_weights"])
            for group in groups
        ], dim=-1)
        slots = settings["combiner_factors"] // 2
    else:
        signals = factors
        slots = settings["combiner_factors"]
    ends = [day - settings["label_days"] - 1 for day in days]
    selections = expanding_selection(signals, target, ends, settings, slots)
    del signals
    factors = factors.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
    if not direct and factors.shape[-1]:
        grams, rhs, counts = cumulative_moments(factors, target)
    qr = ExpandingQR(factors, target) if groups and not direct else None
    predictions, shapes = [], []
    fallback = 0
    for day, end, selected in zip(days, ends, selections):
        indices = ([idx for i in selected for idx in groups[i]["indices"]] if groups else selected)
        if not indices:
            predictions.append(torch.zeros_like(target[day]))
            shapes.append((0, 0, 0))
            continue
        if not direct:
            cols = torch.tensor(indices + [factors.shape[-1]], device=target.device)
            gram = grams[end - 1][cols[:, None], cols]
            if gram.isfinite().all():
                eigenvalues = torch.linalg.eigvalsh(gram)
                if eigenvalues[0] > 1e-8 * eigenvalues[-1]:
                    coef = torch.linalg.solve(gram, rhs[end - 1, cols])
                    pred = factors[day, :, indices].double() @ coef[:-1] + coef[-1]
                    predictions.append(pred.float())
                    shapes.append((int(counts[end - 1]), len(indices), 0))
                    continue
        if qr is not None:
            pred = qr.predict(end, day, indices)
            predictions.append(pred)
            shapes.append((int(counts[end - 1]), len(indices), 1))
            fallback += 1
            continue
        pred, shape = direct_fit(factors, target, end, day, indices, bool(groups))
        predictions.append(pred)
        shapes.append(shape)
        fallback += 1
    return torch.stack(predictions), ends, shapes, fallback


class Evaluator:
    def __init__(self, market, data_root, settings, split, direct, *, test_window=None, score_window=None):
        self.direct = direct
        self.settings = settings
        self.split = split
        self.cache = OrderedDict()
        self.memo = {}
        spec = settings["markets"][market]
        training = settings["combiner_train_end_year"]
        end_year = training + (1 if split == "validation" else 4)
        if test_window is not None and split != "test":
            raise ValueError("A custom test window requires the test split")
        test_start, end = test_window or (f"{training + 2}-01-01", f"{end_year}-12-31")
        self.data = StockData(market, spec["start"], end,
                              qlib_path=str((data_root / spec["provider"]).resolve()))
        self.data.df_bak = None
        self.dates = self.data._dates[self.data.max_backtrack_days:-self.data.max_future_days]
        self.horizon = settings["label_days"]
        val_end = self.dates.searchsorted(pd.Timestamp(f"{training + 2}-01-01"))
        if split == "validation":
            start = self.dates.searchsorted(pd.Timestamp(f"{training + 1}-01-01"))
            self.days = range(start, val_end - self.horizon)
            self.period = slice(0, 1 - self.horizon)
        else:
            start = self.dates.searchsorted(pd.Timestamp(test_start))
            if start >= len(self.dates) or start <= self.horizon + 2:
                raise ValueError("The test window must contain signal dates with prior training history")
            self.days = range(start, len(self.dates))
            self.period = slice(0, 1)
        self.score_slice = slice(None)
        if score_window is not None:
            forecast_dates = self.dates[self.days.start:self.days.stop]
            first, last = map(pd.Timestamp, score_window)
            left = forecast_dates.searchsorted(first)
            right = forecast_dates.searchsorted(last, side="right")
            if right <= left:
                raise ValueError("The score window must contain forecast dates")
            self.score_slice = slice(left, right)
        close = Feature(FeatureType.CLOSE)
        target = Ref(close, -self.horizon) / close - 1
        self.target = target.evaluate(self.data, self.period)

    def exposure(self, name, expression):
        if name not in self.cache:
            self.cache[name] = normalize_by_day(expression.evaluate(self.data, self.period))
            if len(self.cache) > 96:
                self.cache.popitem(last=False)
        self.cache.move_to_end(name)
        return self.cache[name]

    def evaluate(self, pool_file, output):
        start = time.perf_counter()
        pool_bytes = pool_file.read_bytes()
        digest = hashlib.sha256(pool_bytes).hexdigest()
        if digest in self.memo:
            metrics, daily, proxy, metadata = self.memo[digest]
        else:
            pool = json.loads(pool_bytes)
            exprs, _ = load_alpha_pool(pool)
            values = [self.exposure(name, expr) for name, expr in zip(pool["exprs"], exprs)]
            factors = (torch.stack(values, dim=-1) if values else
                       self.target.new_empty((*self.target.shape, 0)))
            preds, ends, shapes, fallback = adaptive_predictions(
                factors, self.target, self.days, self.settings, pool.get("groups"), direct=self.direct
            )
            scoring_days = list(self.days[self.score_slice])
            forecast_days = self.dates[scoring_days]
            daily = pd.DataFrame(index=forecast_days.rename("date"))
            daily["last_fit_label_date"] = self.dates[np.asarray(ends[self.score_slice]) - 1 + self.horizon]
            daily[["fit_rows", "fit_factors", "used_svd"]] = np.asarray(shapes[self.score_slice])
            daily["split"] = self.split
            if not (daily.last_fit_label_date < daily.index).all():
                raise AssertionError("A regression fit used an unobservable return")
            metrics, proxy = get_tensor_metrics(preds[self.score_slice], self.target[scoring_days],
                                                 daily=daily, label_days=self.horizon, chunk_size=64)
            metadata = dict(pool_sha256=digest, split=self.split, start=str(forecast_days[0].date()),
                            end=str(forecast_days[-1].date()), forecast_days=len(daily),
                            direct_fits=fallback, elapsed_seconds=time.perf_counter() - start)
            self.memo[digest] = metrics, daily, proxy, metadata

        output.mkdir(parents=True, exist_ok=True)
        daily.to_parquet(output / "daily.parquet")
        np.save(output / "ret_s.npy", proxy.cpu().numpy())
        metrics = {k: v if np.isfinite(v) else None for k, v in metrics.items()}
        write_json(output / "metrics.json", metrics)
        write_json(output / "evaluation.json", metadata)
        print(f"{pool_file.parent.name}/{pool_file.stem} {self.split}: RankIC={metrics['ric']:.6f} "
              f"({time.perf_counter() - start:.1f}s)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market")
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--budgets", nargs="+", type=int)
    parser.add_argument("--split", choices=["validation", "test"], required=True)
    parser.add_argument("--data", type=Path, default=ROOT.parent / "market-data")
    parser.add_argument("--direct", action="store_true", help="Use the checked regression for all days.")
    parser.add_argument("--continuation", action="store_true", help="Read the 10,000-attempt continuation.")
    parser.add_argument("--pool", nargs=2, type=Path, metavar=("FILE", "OUTPUT"))
    args = parser.parse_args()
    settings = json.loads(CONFIG.read_text())
    root = "extensions"
    if args.continuation:
        settings.update(json.loads(CONTINUATION.read_text()))
        root = "extensions-10000"
    evaluator = Evaluator(args.market, args.data, settings, args.split, args.direct)
    if args.pool:
        evaluator.evaluate(*args.pool)
        return
    methods = args.methods or list(settings["methods"])
    budgets = args.budgets or (settings["checkpoints"] if args.split == "validation" else [settings["formula_budget"]])
    for method in methods:
        for budget in budgets:
            path = ROOT / "checkpoints" / root / args.market / method / f"pool_{budget}.json"
            output = ROOT / "results" / root / args.market / method / str(budget) / args.split
            evaluator.evaluate(path, output)


if __name__ == "__main__":
    main()
