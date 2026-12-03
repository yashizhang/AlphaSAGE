"""Build the two providers that require conversion. Download commands are in DATA.md."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


def prepare_csi1000(root):
    dest = root / "cn-study"
    instruments = dest / "instruments"
    instruments.mkdir(parents=True, exist_ok=True)
    for name in ("features", "calendars"):
        link = dest / name
        if not link.exists():
            link.symlink_to(Path("..") / "cn" / name, target_is_directory=True)
    with ZipFile(root / "archives/tushare-qlib.zip") as archive:
        lines = archive.read("cn_data/instruments/csi1000.txt").decode().splitlines()
    intervals = []
    for line in lines:
        symbol, start, end = line.split()
        code, exchange = symbol.split(".")
        intervals.append(f"{exchange}{code}\t{start}\t{end}\n")
    (instruments / "csi1000.txt").write_text("".join(intervals))


def prepare_us(root):
    archives = root / "archives"
    dest = root / "us"
    for name in ("calendars", "features", "instruments"):
        (dest / name).mkdir(parents=True, exist_ok=True)
    start, end = pd.Timestamp("2008-01-01"), pd.Timestamp("2025-03-01")
    spans = pd.read_parquet(archives / "membership_intervals.parquet")
    spans = spans[(spans.start < end) & (spans.end.isna() | (spans.end > start))].copy()
    columns = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "source"]
    bars = pd.read_parquet(archives / "prices.parquet", columns=columns, filters=[
        ("date", ">=", start), ("date", "<", end), ("ticker", "in", [*spans.ticker.unique(), "SPY"])
    ])
    calendar = pd.DatetimeIndex(bars.loc[bars.ticker == "SPY", "date"].sort_values())
    assert calendar.is_unique and len(calendar) > 4000
    assert not bars.duplicated(["ticker", "date"]).any()
    days = calendar.strftime("%Y-%m-%d")
    (dest / "calendars/day.txt").write_text("\n".join(days) + "\n")
    intervals = []
    for row in spans.itertuples():
        left = calendar.searchsorted(row.start)
        right = len(calendar) if pd.isna(row.end) else calendar.searchsorted(row.end)
        if left < right:
            intervals.append(f"{row.ticker}\t{days[left]}\t{days[right-1]}\n")
    (dest / "instruments/sp500.txt").write_text("".join(intervals))

    for ticker, group in bars[bars.ticker != "SPY"].groupby("ticker"):
        records = group.set_index("date").reindex(calendar)
        assert group.date.isin(calendar).all(), ticker
        # Exclude explicitly carried prices and zero-volume sessions. A CRSP
        # close-only record still contains a real return when volume is unknown.
        valid = (records.close > 0) & (records.adj_close > 0) & (records.volume != 0)
        valid &= ~records.source.fillna("").str.startswith("carried")
        close = records.adj_close.where(valid)
        if close.count() == 0:
            continue
        first = close.first_valid_index()
        adjusted = close / close.at[first]
        factor = adjusted / records.close
        features = records[["open", "high", "low"]].where(lambda x: x > 0).mul(factor, axis=0)
        features["close"] = adjusted
        features["volume"] = records.volume.where(records.volume > 0) / factor
        # The source lacks turnover. HLC3 is a disclosed daily typical-price proxy.
        features["vwap"] = (features.high + features.low + features.close) / 3
        features = features.loc[first:close.last_valid_index()]
        folder = dest / "features" / ticker.lower()
        folder.mkdir(exist_ok=True)
        offset = calendar.get_loc(first)
        for name, values in features.items():
            np.r_[offset, values.to_numpy()].astype("<f4").tofile(folder / f"{name}.day.bin")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    opts = parser.parse_args()
    prepare_csi1000(opts.root)
    prepare_us(opts.root)
