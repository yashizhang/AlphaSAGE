"""Verify the cross-market and date-window evaluations and aggregate daily RankIC."""

import hashlib
import json
import math

import pandas as pd

from mine_extensions import CONFIG, ROOT, write_json


COMMON = ("2022-01-01", "2024-12-31")
EARLY = ("2018-01-01", "2020-12-31")
RECENT = ("2025-01-01", "2025-12-31")


def read_panel(market, source_market, budget, window, methods, original=False):
    source = "extensions" if budget == 1000 else "extensions-10000"
    pools = ROOT / "checkpoints" / source / source_market
    if original:
        results = ROOT / "results" / source / market
    else:
        results = ROOT / "results/robustness" / market / f"{source_market}-{budget}" / "_".join(window)
    paired = None
    rows = {}
    for method in methods:
        folder = results / method
        if original:
            folder = folder / str(budget) / "test"
        metadata = json.loads((folder / "evaluation.json").read_text())
        test = json.loads((folder / "metrics.json").read_text())
        pool = pools / method / f"pool_{budget}.json"
        assert hashlib.sha256(pool.read_bytes()).hexdigest() == metadata["pool_sha256"], folder
        daily = pd.read_parquet(folder / "daily.parquet")
        assert daily.index.is_unique and daily.index.is_monotonic_increasing
        assert pd.Timestamp(window[0]) <= daily.index[0] <= daily.index[-1] <= pd.Timestamp(window[1])
        assert daily.index[0].date().isoformat() == metadata["start"]
        assert daily.index[-1].date().isoformat() == metadata["end"]
        assert metadata["forecast_days"] == len(daily)
        assert (daily.last_fit_label_date < daily.index).all()
        assert (daily.finite_targets > 0).all() and daily.rank_ic.notna().all()
        assert daily.finite_prediction_pairs.equals(daily.finite_targets)
        assert math.isclose(test["ric"], daily.rank_ic.mean(), rel_tol=1e-6, abs_tol=1e-8)
        common = daily[["last_fit_label_date", "finite_targets"]]
        if paired is None:
            paired = common
        else:
            pd.testing.assert_frame_equal(common, paired)

        mining = json.loads((pools / method / f"mining_{budget}.json").read_text())
        assert mining["attempts"] == budget and mining["pool_size"] <= 50 and mining["updates"] == budget // 64
        annual = daily.groupby(daily.index.year)["rank_ic"].agg(["mean", "size"])
        rows[method] = dict(rankic=test["ric"], rankicir=test["ricir"], ic=test["ic"],
                            annual={str(year): dict(rankic=float(row["mean"]), days=int(row["size"]))
                                    for year, row in annual.iterrows()},
                            pool_size=mining["pool_size"], pool_sha256=metadata["pool_sha256"])
    reference = rows["B0"]
    for row in rows.values():
        row["delta_vs_b0"] = row["rankic"] - reference["rankic"]
        for year, metrics in row["annual"].items():
            metrics["delta_vs_b0"] = metrics["rankic"] - reference["annual"][year]["rankic"]
    return dict(test_market=market, pool_market=source_market, budget=budget,
                test_start=metadata["start"], test_end=metadata["end"], days=len(paired),
                min_finite_targets=int(paired.finite_targets.min()),
                median_finite_targets=int(paired.finite_targets.median()), methods=rows)


def main():
    settings = json.loads(CONFIG.read_text())
    methods = list(settings["methods"])
    markets = [market for market in settings["markets"] if market != "csi1000"]
    dates = {
        "2018-2020": read_panel("csi1000", "csi1000", 10000, EARLY, methods),
        "2022-2024": read_panel("csi1000", "csi1000", 10000, COMMON, methods, original=True),
        "2025": read_panel("csi1000", "csi1000", 10000, RECENT, methods),
    }
    transferred = {market: read_panel(market, "csi1000", 10000, COMMON, methods) for market in markets}
    mined = {market: {
        "2018-2020": read_panel(market, market, 1000, EARLY, ["B0", "M5"]),
        "2022-2024": read_panel(market, market, 1000, COMMON, ["B0", "M5"]),
    } for market in markets}
    write_json(ROOT / "results/robustness/comparison.json",
               dict(csi1000_dates=dates, transferred_pools=transferred, locally_mined=mined))


if __name__ == "__main__":
    main()
