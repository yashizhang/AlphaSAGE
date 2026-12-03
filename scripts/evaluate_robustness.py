"""Score frozen AlphaSAGE pools on a different market or test window."""

import argparse
import json
from pathlib import Path

from evaluate_extensions import Evaluator
from mine_extensions import CONFIG, CONTINUATION, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", help="Market used to fit the expanding combiner and score forecasts.")
    parser.add_argument("--source-market", help="Market where the formula pool was mined.")
    parser.add_argument("--budget", type=int, required=True, choices=[1000, 10000])
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--window", nargs=2, default=["2022-01-01", "2024-12-31"], metavar=("FROM", "TO"))
    parser.add_argument("--data", type=Path, default=ROOT.parent / "market-data")
    args = parser.parse_args()
    settings = json.loads(CONFIG.read_text())
    source_market = args.source_market or args.market
    methods = args.methods or list(settings["methods"])
    if args.market not in settings["markets"] or source_market not in settings["markets"]:
        parser.error("Unknown target or source market")
    if any(method not in settings["methods"] for method in methods):
        parser.error("Unknown method")
    first, last = args.window
    if not settings["mining_end"] < first <= last:
        parser.error("Use ordered YYYY-MM-DD dates after the mining period")

    root = "extensions"
    if args.budget == 10000:
        settings.update(json.loads(CONTINUATION.read_text()))
        root = "extensions-10000"
    source = ROOT / "checkpoints" / root / source_market
    results = ROOT / "results/robustness" / args.market / f"{source_market}-{args.budget}" / f"{first}_{last}"
    pools = [source / method / f"pool_{args.budget}.json" for method in methods]
    for pool in pools:
        if not pool.is_file():
            parser.error(f"Missing pool: {pool}")
    evaluator = Evaluator(args.market, args.data, settings, "test", False, test_window=(first, last))
    for method, pool in zip(methods, pools):
        evaluator.evaluate(pool, results / method)


if __name__ == "__main__":
    main()
