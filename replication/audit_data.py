"""Audit daily Qlib binary features against the dated instrument intervals."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

FIELDS = ("open", "close", "high", "low", "volume", "vwap")


def audit(root, market):
    provider = {"csi1000": "cn-study", "sp500": "us"}.get(market, "cn")
    provider = root / provider
    calendar = pd.DatetimeIndex(pd.to_datetime((provider / "calendars/day.txt").read_text().splitlines()))
    assert calendar.is_monotonic_increasing and calendar.is_unique and (calendar.dayofweek < 5).all()
    spans = pd.read_csv(provider / f"instruments/{market}.txt", sep="\t", names=["symbol", "start", "end"],
                        parse_dates=["start", "end"])
    symbols = sorted(spans.symbol.unique())
    member = np.zeros((len(calendar), len(symbols)), dtype=bool)
    observed = np.zeros((len(FIELDS), *member.shape), dtype=bool)
    missing_symbols = []
    for col, symbol in enumerate(symbols):
        for row in spans[spans.symbol == symbol].itertuples():
            i, j = calendar.searchsorted(row.start), calendar.searchsorted(row.end, side="right")
            assert not member[i:j, col].any(), (symbol, row)
            member[i:j, col] = True
        folder = provider / "features" / symbol.lower()
        if not folder.exists():
            missing_symbols.append(symbol)
            continue
        for k, field in enumerate(FIELDS):
            path = folder / f"{field}.day.bin"
            if path.exists():
                binary = np.fromfile(path, dtype="<f4")
                i = int(binary[0])
                assert i == binary[0] and 0 <= i <= len(calendar) - len(binary) + 1
                values = binary[1:]
                assert not np.isinf(values).any(), (field, symbol)
                observed[k, i:i + len(values), col] = np.isfinite(values)
    close = observed[FIELDS.index("close")]
    targets = np.zeros_like(member)
    targets[:-20] = member[:-20] & close[:-20] & member[20:] & close[20:]
    periods = {
        "gfn": ("2015-03-31" if market == "csi1000" else "2010-01-01", "2016-12-31"),
        "intermediate": ("2018-01-01", "2020-12-31"),
        "validation": ("2021-01-01", "2021-12-31"),
        "test": ("2022-01-01", "2024-12-31"),
    }
    if market == "sp500":
        periods["paper_validation"] = ("2017-01-01", "2017-12-31")
    result = {}
    for name, (start, end) in periods.items():
        i, j = calendar.searchsorted(pd.Timestamp(start)), calendar.searchsorted(pd.Timestamp(end), side="right")
        assert i >= 100 and j + 30 <= len(calendar)
        mask = member[i:j]
        counts = mask.sum(axis=1)
        feature_counts = (observed[:, i:j] & mask).sum(axis=(1, 2))
        labels = targets[i:j].sum(axis=1)
        assert counts.min() > 0 and labels.min() > 0 and feature_counts.min() > 0
        result[name] = dict(first=str(calendar[i].date()), last=str(calendar[j-1].date()), days=int(j-i),
                            history_from=str(calendar[i-100].date()), padded_through=str(calendar[j+29].date()),
                            last_label_date=str(calendar[j+19].date()), distinct_members=int(mask.any(axis=0).sum()),
                            min_members=int(counts.min()), max_members=int(counts.max()), member_days=int(counts.sum()),
                            finite_member_days=dict(zip(FIELDS, feature_counts.tolist())),
                            finite_labels=int(labels.sum()), min_labels=int(labels.min()),
                            membership_exits_within_horizon=int((mask & ~member[i+20:j+20]).sum()))
    return dict(region="us" if market == "sp500" else "cn", calendar=[str(calendar[0].date()), str(calendar[-1].date())],
                input_spans=len(spans), missing_feature_directories=missing_symbols, periods=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("market", choices=["csi300", "csi500", "csi1000", "sp500"])
    opts = parser.parse_args()
    print(json.dumps(audit(opts.root, opts.market), indent=2))
