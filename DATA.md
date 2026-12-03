# Market data for the reduced-budget AlphaSAGE experiment

This is an approximate data replication. All four stock universes use dated membership intervals. The authors publish a Chinese data builder and identify a US panel they cannot redistribute. They do not identify immutable snapshots of either market. The replacement sources are retrospective snapshots. Historical vendor revisions cannot be measured from those snapshots alone. [Author’s data clarification](https://github.com/BerkinChen/AlphaSAGE/issues/1) · [AlphaSAGE paper, §4.1 and Appendix D](https://arxiv.org/pdf/2509.25055)

## Data requirements and dates

The loader reads daily open, close, high, low, volume and VWAP in that order. It requests 100 exchange sessions before the first scored day and 30 after the last. The prediction target is the 20-session adjusted return, `close[t+20] / close[t] - 1`. The five available rolling lengths are 10, 20, 30, 40 and 50 sessions. Nested formulas can request more history than a single operator. The upstream environment handles expressions that exceed its 100-session limit. [StockData](src/alphagen_qlib/stock_data.py) · [Expression semantics](src/alphagen/data/expression.py) · [Action space](src/alpha_gfn/config.py)

| Stage | CSI300, CSI500 | CSI1000 | S&P 500 |
|---|---|---|---|
| Mine the GFN pool | 2010–2016 | March 31, 2015 through 2016 | 2010–2016 |
| Log intermediate pool IC | 2018–2020 | 2018–2020 | 2018–2020 |
| Common adaptive evaluation | History through 2020, validate 2021, test 2022–2024 | Same dates, shorter history | Same dates |
| Paper-period US evaluation | | | History through 2016, validate 2017, test 2018–2020 |

The paper calls 2010–2020 the Chinese training period. The released mining script ends in 2016 for every market. Its 2018–2020 scores are diagnostic. The README’s second stage uses subsequent realized returns in an expanding regression. The paper specifies an earlier US validation and test because its US source ends in 2020. We keep the same US pool for both evaluations. [Training script](train_gfn.py) · [Adaptive evaluation](run_adaptive_combination.py) · [Paper](https://arxiv.org/abs/2509.25055)

## Sources

| Input | Pinned source | Use |
|---|---|---|
| Chinese prices, CSI300 and CSI500 membership | [Qlib community archive, December 2, 2026](https://github.com/chenditc/investment_data/releases/tag/2026-12-02) | Qlib daily features and historical constituent intervals. The publisher uses Tushare data, computes traded value divided by volume for VWAP and normalizes prices and volume to Qlib units. The normalized price levels differ from the authors’ BaoStock convention. |
| CSI1000 membership | [Tushare-based Qlib snapshot, revision ee0fa6b](https://huggingface.co/datasets/joshuaxql/qlib_data/tree/ee0fa6b2299cb5e927d2df491888c84f6c9c027a) | Dated monthly index-weight history. Only the instrument file is used. Shanghai and Shenzhen identifiers are translated to the price provider’s symbol format. |
| US prices and membership | [S&P 500 historical panel, December 2026 snapshot](https://github.com/Johnbrick123/sp500-data/releases/tag/snapshot-2026-12) | Adjusted closes, vendor OHLCV and dated, half-open constituent intervals. The source retains removed companies and disambiguates recycled tickers. |

The official Qlib download utility successfully retrieved both v2 daily archives through its configured mirror. The CN price calendar ends September 25, 2020 and the archive has CSI300 and CSI500 membership. It has no CSI1000 file. The US archive has dated S&P 500 membership, ends November 10, 2020 and lacks VWAP. Neither has the forward padding for the released intermediate evaluation. Qlib’s README also directs users to the community Chinese archive. The BaoStock client used by the authors timed out connecting to its data server from this host. [Qlib data instructions](https://github.com/microsoft/qlib#data-preparation) · [Qlib v2 releases](https://github.com/SunsetWolf/qlib_dataset/releases/tag/v2) · [Authors’ BaoStock builder](src/data_collection/fetch_baostock_data.py)

CSI1000 launched on October 17, 2014. Its 2004 index base date does not establish investable membership in 2010. The price bundle lists only three constituents at October 31, 2014 and reaches a full-sized universe in May 2015. The independent constituent file has exactly 1,000 on every trading day from October 31, 2014 through the end of the experiment’s padding. We start mining on March 31, 2015, after 100 sessions of that history. Monthly snapshots can record intra-month changes later than their effective date. This limitation applies to the Tushare-derived universe histories. [CSI issuer factsheet](https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/indices/detail/files/zh_CN/000852factsheet.pdf) · [Chinese archive’s interval construction](https://github.com/chenditc/investment_data/blob/1114a57210c59cf0a13d69ec07465e1e73137cbc/qlib/dump_index_weight.py)

The US conversion uses SPY’s observed trading sessions from January 2008 through February 2025. Each ticker’s first usable adjusted close in this panel is the normalization base. If `C` is the vendor close, `A` its adjusted close and `A0` that base, the Qlib close is `A/A0`, the OHLC adjustment multiplier is `(A/A0)/C`, and volume is divided by that multiplier. Subsequent common adjustment factors cancel in the price ratio. Explicit carried quotes and zero-volume bars are excluded. A genuine close-only observation contributes to the close field and target. Missing OHLCV cells stay missing. The source lacks traded value or trade-level VWAP. The US VWAP feature uses the mean of adjusted daily high, low and close. Its effect can extend to any expression containing VWAP. [Source price conventions and gaps](https://github.com/Johnbrick123/sp500-data) · [Conversion](replication/prepare.py)

## Reproduce the providers

Run the following in the AlphaSAGE checkout with the project environment installed. The durable data directory is its sibling `../market-data`. The first two commands exercise the official downloader in the adjacent Qlib checkout.

```bash
.venv/bin/python ../qlib-upstream/scripts/get_data.py qlib_data --region cn --target_dir ../market-data/official-cn
.venv/bin/python ../qlib-upstream/scripts/get_data.py qlib_data --region us --target_dir ../market-data/official-us

root=../market-data
mkdir -p "$root/archives" "$root/cn"
cn_url=https://github.com/chenditc/investment_data/releases/download/2026-12-02
curl -fL "$cn_url/qlib_bin.tar.gz" -o "$root/archives/qlib_bin_2026-12-02.tar.gz"
curl -fL "$cn_url/qlib_bin.manifest.json" -o "$root/archives/qlib_bin_2026-12-02.manifest.json"
tar -xzf "$root/archives/qlib_bin_2026-12-02.tar.gz" -C "$root/cn" --strip-components=1
curl -fL 'https://huggingface.co/datasets/joshuaxql/qlib_data/resolve/ee0fa6b2299cb5e927d2df491888c84f6c9c027a/cn_data.zip?download=true' -o "$root/archives/tushare-qlib.zip"
us_url=https://github.com/Johnbrick123/sp500-data/releases/download/snapshot-2026-12
for name in prices.parquet membership_intervals.parquet verification_report.txt; do
    curl -fL "$us_url/$name" -o "$root/archives/$name"
done
.venv/bin/python replication/prepare.py "$root"
for market in csi300 csi500 csi1000 sp500; do
    .venv/bin/python replication/audit_data.py "$root" "$market" > "results/$market-data.json"
done
```

| Download | SHA-256 |
|---|---|
| CN community archive | `c8f8a21d87fe3f4a1a084b10d86209f2a5c0951f52236bbaa50562175c2243e3` |
| CSI1000 membership source archive | `50d6fbb35634eb858f0e665e4811cbcbdcaccfba1d1e0084e8b7227deae17757` |
| US price parquet | `d078a56d7b1c36ebe5119023adc65dbce778eabf29304529607d8be417e6b395` |
| US membership parquet | `c6397dfba383aa5eee97caaf6bed2f4a84d6f94224c1988915651086fbe8dd9a` |
| Official CN v2 zip | `8a323fec32e1bd0c1662c1fc753ad033f190523e450936e63c9509796ea32e41` |
| Official US v2 zip | `20e3283009784843dcfe690488bf3aa739e64159f1da51a9ec33dd3fb647187f` |

The Chinese release manifest identifies Dolt snapshot `h8vivj768ctg35ukf4r623invcuh10tf` and exporter commit `1114a57210c59cf0a13d69ec07465e1e73137cbc`. [Publisher manifest](https://github.com/chenditc/investment_data/releases/download/2026-12-02/qlib_bin.manifest.json)

## Verification

The provider calendars match every XSHG and XNYS session in `exchange-calendars==4.11.3` from January 2008 through February 2025. The Chinese calendar contains 4,169 sessions and the US calendar 4,318 over those dates. The audit checks every disjoint, inclusive symbol interval, intersects it with the exchange calendar, reads the six binary feature files and counts finite observations against expected member-days. In the US conversion, an exclusive source removal date becomes the previous exchange session. One archived CSI300 symbol, SHT00018, lacks prices and left in 2006, before the earliest required padding. [Calendar comparison](results/calendars.json) · [Coverage calculation](replication/audit_data.py)

The independent calendar comparison runs in an isolated environment.

```bash
uv run --isolated --no-project --python python3.11 --with exchange-calendars==4.11.3 python - <<'PY'
from pathlib import Path
import exchange_calendars as xc
import pandas as pd

for exchange, provider in [('XSHG', 'cn'), ('XNYS', 'us')]:
    path = Path(f'../market-data/{provider}/calendars/day.txt')
    observed = pd.DatetimeIndex(path.read_text().splitlines())
    observed = observed[(observed >= '2008-01-01') & (observed <= '2025-02-28')]
    expected = xc.get_calendar(exchange, start='2008-01-01', end='2025-02-28').sessions
    assert observed.tolist() == expected.tz_localize(None).tolist(), exchange
    print(exchange, len(observed), 'matching sessions')
PY
```

| Universe | Mining days | Distinct mining members | Mining VWAP field present | Mining 20-day label present | Test days | Members per test day | Test 20-day label present |
|---|---:|---:|---:|---:|---:|---:|---:|
| CSI300 | 1,700 | 542 | 96.56% | 93.55% | 726 | 300 | 99.01% |
| CSI500 | 1,700 | 1,059 | 95.20% | 91.20% | 726 | 500–501 | 97.94% |
| CSI1000 | 432 | 1,360 | 87.88% | 82.02% | 726 | 1,000 | 98.10% |
| S&P 500 | 1,762 | 648 | 98.37% proxy | 99.66% | 753 | 503–506 | 99.74% |

For the Chinese panels all six fields have the same finite coverage within each period. US close covers 99.99% of mining member-days, with more missing OHLCV in early years because some recovered historical records have only close. The experiment preserves gaps in the raw fields. The upstream factor normalizer turns NaN exposures into zero and can retain infinite values produced by an expression. The audit files give exact counts for every feature and split, padded dates, minimum daily label counts and exits during the return horizon. [CSI300](results/csi300-data.json) · [CSI500](results/csi500-data.json) · [CSI1000](results/csi1000-data.json) · [S&P 500](results/sp500-data.json) · [Effect on evaluation](REPLICATION.md#numerical-check-of-the-adaptive-regression)

The last 2024 Chinese targets mature on February 6, 2025, the US targets on January 31. Those prices are used to score December predictions. Each adaptive fit uses signal dates strictly before prediction day minus 21 sessions. The latest possible fitted label is realized two sessions before prediction. Factors draw only on current and historical bars. In the paper-period US sensitivity, the last 2016 mining labels mature January 31, 2017, overlapping the beginning of the 2017 validation window. Only the 2018–2020 interval is used for its test comparison. The common 2021–2024 evaluation starts well after the mining labels mature.

On a June 2022 sample, the expression engine’s labels matched direct calculations from Qlib’s date-indexed close rows for 5,740 finite CSI300, 9,464 CSI500, 18,935 CSI1000 and 10,532 US stock-days. We increased every later feature value by 25% after a mid-month cutoff. The forward labels changed, and all 50 final factors in each market retained identical values through the cutoff. The same check compared all six tensor channels with the independent named columns. [CSI300 check](results/csi300-run.json) · [CSI500 check](results/csi500-run.json) · [CSI1000 check](results/csi1000-run.json) · [US check](results/sp500-run.json)

Qlib applies the constituent mask to both closes in a label. An exit or missing price at the horizon can therefore remove a member-day from scoring. This creates outcome-availability bias in the upstream return statistic. It also reduces the number of usable Chinese labels during suspensions. A dated membership ledger prevents present-day membership substitution, but does not recover the delisting proceeds or an executable portfolio. [Target definition](train_gfn.py) · [Scoring implementation](src/alphagen/utils/correlation.py)
