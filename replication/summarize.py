"""Cross-check the published aggregates against the dated daily evaluation outputs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def summarize(market, year, checked=False):
    root = Path("results")
    folder = (root / "checked" if checked else root) / f"{market}-{year}"
    coverage = json.loads((root / f"{market}-data.json").read_text())["periods"]
    run = json.loads((root / f"{market}-run.json").read_text())
    metrics = json.loads((folder / "metrics.json").read_text())
    daily = pd.read_parquet(folder / "daily.parquet")
    assert daily.index.is_unique and daily.index.is_monotonic_increasing
    assert (daily.last_fit_label_date < daily.index).all()
    np.testing.assert_array_equal(daily.last_fit_label_date.to_numpy()[2:], daily.index.to_numpy()[:-2])
    assert np.isfinite(daily[["ic", "rank_ic", "return_proxy"]]).all().all()
    diagnostics = {}
    for split, part in daily.groupby("split"):
        name = split if year == 2020 else {"validation": "paper_validation", "test": "intermediate"}[split]
        period = coverage[name]
        assert (str(part.index[0].date()), str(part.index[-1].date()), len(part)) == (
            period["first"], period["last"], period["days"])
        assert int(part.finite_targets.sum()) == period["finite_labels"]
        missing = part.finite_targets - part.finite_prediction_pairs
        assert (missing >= 0).all()
        if checked:
            assert (missing == 0).all()
        diagnostics[split] = {
            "observable_targets": int(part.finite_targets.sum()),
            "missing_forecast_pairs": int(missing.sum()),
            "days_with_missing_forecasts": int((missing > 0).sum()),
            "constant_score_days": int(((part.finite_prediction_pairs > 0) & ~part.varying_score).sum()),
            "one_row_fits": int((part.fit_rows == 1).sum()),
            "svd_fits": int(part.used_svd.sum()),
        }
        for series, mean, ratio in [("ic", "ic", "icir"), ("rank_ic", "ric", "ricir")]:
            values = part[series].astype(float)
            reported = metrics[split.capitalize()]
            std = values.std()
            np.testing.assert_allclose([values.mean(), values.mean() / (std if std > 1e-6 else 1.0)],
                                       [reported[mean], reported[ratio]], rtol=2e-5, atol=1e-7)
    test = daily[daily.split == "test"]
    np.testing.assert_array_equal(test.return_proxy, np.load(folder / "ret_s.npy"))
    return {"training_pool_size": run["checkpoints"]["999"]["size"],
            "training_sessions": coverage["gfn"]["days"], "validation": metrics["Validation"],
            "test": metrics["Test"], "yearly_test_rank_ic": test.rank_ic.groupby(test.index.year).mean().to_dict(),
            "scored_dates": len(daily), "diagnostics": diagnostics}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checked", action="store_true")
    opts = parser.parse_args()
    keys = [(m, 2020) for m in ("csi300", "csi500", "csi1000", "sp500")] + [("sp500", 2016)]
    comparison = {f"{m}-{y}": summarize(m, y, opts.checked) for m, y in keys}
    print(json.dumps(comparison, indent=2, allow_nan=False))
