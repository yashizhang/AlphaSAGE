"""Check the saved training outputs, Qlib field order, labels and factor causality."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from alphagen_generic.features import target
from alphagen_qlib.stock_data import FeatureType, StockData
from run_adaptive_combination import load_alpha_pool_by_path


def verify(market, provider):
    run = Path("data/gfn_logs/pool_50") / f"gfn_gnn_{market}_50_0-0.01-1.0-1.0-1.0-0.3-linear-0.0"
    journal = EventAccumulator(str(run)).Reload()
    scalars = {}
    for tag in ("pool/size", "pool/best_single_ic", "test/ic", "test/rank_ic", "weights/ssl_weight", "weights/nov_weight"):
        events = journal.Scalars(tag)
        assert [event.step for event in events] == [499, 999], (tag, events)
        scalars[tag] = [event.value for event in events]
        assert np.isfinite(scalars[tag]).all()
    for tag, initial in [("weights/ssl_weight", 1.0), ("weights/nov_weight", 0.3)]:
        np.testing.assert_allclose(scalars[tag], initial * np.array([0.501, 0.001]), rtol=1e-6)

    checkpoints = {}
    previous_state = None
    for step in (499, 999):
        pool = run / f"pool_{step}.json"
        model = run / f"model_{step}.pt"
        expressions, weights = load_alpha_pool_by_path(str(pool))
        assert 0 < len(expressions) == len(weights) <= 50 and np.isfinite(weights).all()
        state = torch.load(model, map_location="cpu", weights_only=True)
        assert all(t.isfinite().all() for t in state.values())
        checkpoints[step] = {"size": len(expressions), "distinct": len(set(map(str, expressions))),
                             "pool_sha256": hashlib.sha256(pool.read_bytes()).hexdigest(),
                             "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest()}
        if previous_state is not None:
            changed = [key for key in state if not torch.equal(previous_state[key], state[key])]
            assert any("encoder" in key and "weight" in key for key in changed)
            checkpoints[step]["changed_parameter_tensors_since_499"] = len(changed)
        previous_state = state

    data = StockData(market, "2022-06-01", "2022-06-30", device="cpu", qlib_path=str(provider))
    close_table = data.df_bak["$close"].unstack("instrument").reindex(index=data._dates, columns=data._stock_ids)
    first, stop = data.max_backtrack_days, data.max_backtrack_days + data.n_days
    for field in FeatureType:
        series = data.df_bak[f"${field.name.lower()}"].unstack("instrument")
        series = series.reindex(index=data._dates, columns=data._stock_ids)
        np.testing.assert_allclose(data.data[:, field].numpy(), series.to_numpy(), equal_nan=True)
    expected = close_table.iloc[first+20:stop+20].to_numpy() / close_table.iloc[first:stop].to_numpy() - 1
    realized = target.evaluate(data)
    np.testing.assert_allclose(realized.numpy(), expected, equal_nan=True)
    assert np.isfinite(expected).any(axis=1).all()

    # Perturb every later market bar. Factors for the prefix must be identical
    # while labels that mature later must respond to the changed closes.
    cutoff = data.n_days // 2
    changed = copy.copy(data)
    changed.data = data.data.clone()
    changed.data[first + cutoff + 1:] *= 1.25
    for expr in expressions:
        torch.testing.assert_close(expr.evaluate(data)[:cutoff+1], expr.evaluate(changed)[:cutoff+1],
                                   rtol=0, atol=0, equal_nan=True)
    diff = (target.evaluate(changed)[:cutoff+1] - realized[:cutoff+1]).abs()
    assert diff[diff.isfinite()].max() > 0
    return {"checkpoints": checkpoints, "scalars_at_499_999": scalars,
            "future_perturbation_cutoff": str(data._dates[first+cutoff].date()),
            "factor_prefixes_unchanged": len(expressions), "checked_label_cells": int(np.isfinite(expected).sum())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market")
    parser.add_argument("provider", type=Path)
    opts = parser.parse_args()
    print(json.dumps(verify(opts.market, opts.provider), indent=2))
