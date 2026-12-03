"""Evaluate the selected 2023 M5 study from its released formula pools."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from evaluate_extensions import Evaluator
from mine_extensions import CONFIG, CONTINUATION, ROOT, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT.parent / "market-data", help="Qlib provider root.")
    parser.add_argument("--output", type=Path, default=ROOT / "results/m5-2023", help="Evaluation output directory.")
    args = parser.parse_args()

    study = json.loads((ROOT / "configs/m5_2023.json").read_text())
    settings = {**json.loads(CONFIG.read_text()), **json.loads(CONTINUATION.read_text())}
    if settings["formula_budget"] != study["formula_attempts"]:
        raise ValueError("The continuation budget differs from the selected study")
    pools = ROOT / "results/m5-2023/pools"
    provenance = json.loads((pools / "provenance.json").read_text())
    candidate, baseline = study["candidate"], study["baseline"]
    methods = (candidate, baseline)
    for method in methods:
        path = pools / f"{method}.json"
        if hashlib.sha256(path.read_bytes()).hexdigest() != provenance[method]["pool_sha256"]:
            raise ValueError(f"Pool fingerprint differs from the selected study: {path}")

    windows = [("validation", study["source_market"], None)]
    windows.extend(("test", market, study["test_window"]) for market in study["test_markets"])
    summary = dict(study=study, validation={}, test={})
    for split, market, window in windows:
        evaluator = Evaluator(market, args.data, settings, split, False, score_window=window)
        location = args.output / split / market
        measurements = {}
        reference_days = None
        for method in methods:
            destination = location / method
            evaluator.evaluate(pools / f"{method}.json", destination)
            scores = json.loads((destination / "metrics.json").read_text())
            days = pd.read_parquet(destination / "daily.parquet")
            coverage = days[["last_fit_label_date", "finite_targets"]]
            if reference_days is None:
                reference_days = coverage
            else:
                pd.testing.assert_frame_equal(coverage, reference_days)
            if not days.finite_prediction_pairs.equals(days.finite_targets):
                raise ValueError(f"Non-finite predictions for {method} in {market}")
            measurements[method] = scores
        gain = measurements[candidate]["ric"] - measurements[baseline]["ric"]
        summary[split][market] = dict(
            methods=measurements,
            delta_rankic=gain,
            start=reference_days.index[0].date().isoformat(),
            end=reference_days.index[-1].date().isoformat(),
            sessions=len(reference_days),
        )
    write_json(args.output / "summary.json", summary)


if __name__ == "__main__":
    main()
