# AlphaSAGE at 1,000 episodes

**Start the next GFlowNet experiment on CSI1000.** It ranked first on 2021 validation and 2022–2024 test RankIC under both the released evaluator and the numerical check. Its test RankIC was 0.0922 and 0.0917 respectively, and was positive in each test year. CSI500 is the closest comparison with the numerical check (0.0880) and has the full 2010–2016 mining history. CSI300 ranked second under the released evaluator (0.0795). The 0.0037 gap between CSI1000 and CSI500 in the numerical check is small for a single seed, particularly given CSI1000’s 432 mining sessions and lower label coverage. [Released evaluation](results/comparison.json) · [Numerical check](results/checked/comparison.json) · [Data coverage](DATA.md)

## Held-out results

| Universe | 2021 validation RankIC | 2022–2024 IC | ICIR | RankIC | RankICIR | Yearly test RankIC, 2022 / 2023 / 2024 |
|---|---:|---:|---:|---:|---:|---|
| CSI1000 | 0.0749 | 0.0788 | 0.7116 | 0.0922 | 0.8635 | 0.1155 / 0.1024 / 0.0586 |
| CSI300 | 0.0080 | 0.0628 | 0.5790 | 0.0795 | 0.6515 | 0.1247 / 0.0521 / 0.0616 |
| S&P 500 | 0.0207 | −0.00000033 | −0.0715 | 0.0078 | 0.0823 | 0.0246 / −0.0009 / −0.0004 |
| CSI500 | 0.0054 | −0.0065 | −0.1937 | −0.0360 | −0.2080 | −0.1028 / −0.0657 / 0.0604 |

CSI300 led CSI1000 in 2022 and narrowly in 2024. CSI1000’s three-year lead comes mainly from 2023, when its RankIC was 0.1024 against CSI300’s 0.0521.

The table uses the released evaluator’s signed daily correlations and its standard-deviation guard. If either daily standard deviation is below 0.001, the Pearson routine sets the denominator to one. This can yield very small IC values for small-scale predictions. The information ratios divide the daily mean by the daily sample standard deviation. For the US paper-period evaluation, the same pool gave 2017 validation RankIC of 0.0014 and 2018–2020 test RankIC of −0.0135, with test IC of −0.000019. [CSI1000](results/csi1000-2020/metrics.json) · [CSI300](results/csi300-2020/metrics.json) · [US common period](results/sp500-2020/metrics.json) · [CSI500](results/csi500-2020/metrics.json) · [US paper period](results/sp500-2016/metrics.json)

The paper reports absolute RankIC of 0.096 for CSI1000, 0.094 for CSI300, 0.084 for CSI500 and 0.038 for the S&P 500. Data vintages, factor filtering, mining periods, the US VWAP proxy and episode counts limit direct comparison. Isolating the budget effect would require a matched full-budget run on these inputs. [Paper, Table 1 and Appendix D](https://arxiv.org/pdf/2509.25055)

### Numerical check of the adaptive regression

The original CSI500 validation metrics include 170 of 243 days on which every forecast for a stock with an observable target was non-finite. The scorer assigned zero IC, RankIC and return on those days, covering 83,241 stock-days. The pipeline logged no regression exception. On January 21, 2021 it had 495 usable labels. Two selected power expressions had produced infinite normalized exposures in the fitting history. The upstream rank filters reduced 1,233,871 labeled rows and 15 candidate factors to a single observation. Its design, including the intercept, was `[-inf, 1]`. Replaying the original evaluation reproduced its daily metrics. [Recorded design](results/csi500-solver-probe.json) · [Daily CSI500 results](results/csi500-2020/daily.parquet)

The separate `eval-checked` command uses the same pools, selection statistics, thresholds, dates and regression target. Once those statistics are computed, it replaces non-finite standardized regression exposures with zero, the released pipeline’s treatment of missing standardized exposures. It uses the original CUDA least-squares solve for ordinary systems and double-precision, minimum-norm SVD for underdetermined or failed fits. It records the effective matrix size, solver use, observable label count, paired forecast count and whether the scores vary across stocks each day. The original `eval` command retains the released numerical behavior. [Evaluator](run_adaptive_combination.py) · [PyTorch 2.4 least-squares documentation](https://github.com/pytorch/pytorch/blob/v2.4.0/torch/linalg/__init__.py)

| Universe and test period | Released test RankIC | Checked validation RankIC | Checked test IC | Checked test RankIC | Checked test RankICIR |
|---|---:|---:|---:|---:|---:|
| CSI1000, 2022–2024 | 0.0922 | 0.0760 | 0.0796 | 0.0917 | 0.8714 |
| CSI500, 2022–2024 | −0.0360 | 0.0429 | 0.0596 | 0.0880 | 0.8187 |
| CSI300, 2022–2024 | 0.0795 | 0.0190 | 0.0641 | 0.0821 | 0.6850 |
| S&P 500, 2022–2024 | 0.0078 | 0.0207 | −0.00000033 | 0.0078 | 0.0823 |
| S&P 500, 2018–2020 | −0.0135 | 0.0014 | −0.000019 | −0.0135 | −0.1160 |

Every observable target received a finite checked forecast in all five evaluations. In CSI500, the original test regressions retained one or two factors after the rank filters. With finite exposures the same filters retained 16–18. No Chinese fit required the fallback solver after the exposures were made finite. Checked CSI500 led CSI1000 in 2022 (0.1179 versus 0.1147) and 2024 (0.0801 versus 0.0614). CSI1000’s 2023 advantage (0.0989 versus 0.0660) put it first over the full test period. [CSI500 checked daily results](results/checked/csi500-2020/daily.parquet) · [Full checked results](results/checked/comparison.json)

The two US evaluations produced identical daily metrics under both numerical settings. The checked US regression gave a constant cross-sectional score on 77 of 753 common-period test days and 637 of 756 paper-period test days. On those dates it retained one observation for one factor plus an intercept. Such a score supplies no stock ordering, even when the top-quintile return statistic reports a return. [US common-period daily results](results/checked/sp500-2020/daily.parquet) · [US paper-period daily results](results/checked/sp500-2016/daily.parquet)

### Pool generation

| Market | Expressions at 500 / 1,000 episodes | Best absolute mining IC at 1,000 | Intermediate ensemble IC / RankIC at 1,000 | A100 training loop |
|---|---:|---:|---:|---:|
| CSI300 | 39 / 50 | 0.0339 | 0.0020 / −0.0058 | 4m 57s |
| CSI500 | 37 / 50 | 0.0476 | 0.0063 / 0.0137 | 5m 48s |
| CSI1000 | 37 / 50 | 0.0763 | −0.0119 / −0.0002 | 4m 00s |
| S&P 500 | 37 / 50 | 0.0185 | 0.0000 / 0.0049 | 3m 18s |

Every final pool contained 50 distinct expressions. In each run all 11 saved policy parameter tensors changed between checkpoints 499 and 999. The four mining loops used 18m 03s of combined A100 time, excluding data loading and adaptive evaluation. The intermediate ensemble uses pool weights. The adaptive results above refit a linear combination using observable past returns. The two scores measure different predictors. [CSI300 training audit](results/csi300-run.json) · [CSI500 training audit](results/csi500-run.json) · [CSI1000 training audit](results/csi1000-run.json) · [US training audit](results/sp500-run.json)

### Return statistics

| Test window | Upstream annual return proxy | Upstream Sharpe | Maximum drawdown magnitude |
|---|---:|---:|---:|
| CSI1000, 2022–2024 | 6.71% | 1.10 | 23.16% |
| CSI300, 2022–2024 | 6.37% | 1.33 | 18.45% |
| CSI500, 2022–2024 | −7.00% | −1.49 | 41.26% |
| S&P 500, 2022–2024 | 8.89% | 2.23 | 15.99% |
| S&P 500, 2018–2020 | 13.30% | 2.68 | 23.52% |

The released evaluator averages the top 20% of observable stock returns in every market, divides overlapping 20-session returns by 20, annualizes their sum over three years and computes drawdown on an additive curve. The validation return field also divides its one-year sum by three. The paper uses a US long/short decile portfolio. Overlap smooths volatility, and the returns contain market exposure and omit transaction costs. The research ranking therefore uses correlation metrics. [Metric implementation](src/alphagen/utils/correlation.py) · [Upstream Sharpe discussion](https://github.com/BerkinChen/AlphaSAGE/issues/5)

## Experiment

Each market receives one seed-0 pool and one GPU. The comparison uses the README’s adaptive combiner on the same 2022–2024 dates, with a second evaluation of the US pool on the paper’s 2018–2020 dates. The primary comparison is signed test RankIC, the mean daily cross-sectional Spearman correlation with the 20-session return. Pearson IC, year-by-year results and historical data quality provide context for choosing a research universe. [Data, splits and coverage](DATA.md) · [Official implementation](https://github.com/BerkinChen/AlphaSAGE/tree/517467a34909512a92d6e3139df54891957560de)

| Training setting | Value |
|---|---|
| Episodes, trajectories per episode, seed | 1,000, 1, 0 |
| Encoder | RGCN with two layers, six relation types and hidden dimension 128 |
| Pool capacity, maximum expression length | 50 expressions, 20 tokens |
| Optimizer, learning rate, update frequency | Adam, 0.0001, every 64 episodes |
| Entropy coefficient and temperature | 0.01 and 1.0 |
| Mask dropout probability | 1.0, scaled by expression length in the upstream mask |
| Initial SSL and novelty weights | 1.0 and 0.3 |
| Decay, final ratio | Linear, 0.0 |
| Log and save interval | 500 episodes, yielding zero-based checkpoints 499 and 999 |
| Adaptive configuration | Expanding window, 20 factors, absolute RankIC threshold 0.015, absolute RankICIR threshold 0.15, rank chunk size 400, 20-session label, seed 0 |

The runner passes every README mining argument explicitly. The library keeps the released policy, expression grammar, pool admission rules, entropy-regularized trajectory-balance loss and reward. The paper’s Table 4 gives 10,000 episodes for CSI300 and 20,000 for CSI500 and the S&P 500. Its footnote leaves CSI1000 unspecified. The README combination example selects up to 20 factors, while the checked-in `eval.sh` specifies 50. We use the documented 20 on every market and do no market-specific threshold search. [README](README.md) · [Training configuration](src/alpha_gfn/config.py) · [Paper, Appendix D.2](https://arxiv.org/pdf/2509.25055)

### Reward schedule

The upstream scheduler advances after every sampled trajectory. For zero-based episode `e`, the applied SSL weight is `1 - e/1000` and novelty is `0.3 * (1 - e/1000)`. The last trajectory still receives positive bonuses. The scheduler reaches zero after that trajectory. The decay takes one tenth as many samples as a 10,000-episode run and one twentieth as many as a 20,000-episode run. There are 15 possible optimizer steps, at sample counts 64 through 960. The upstream loop leaves the final 40 accumulated samples without a parameter update. The pool can still change during those samples. [Training loop](train_gfn.py)

| Sample number | Zero-based episode | SSL weight | Novelty weight |
|---:|---:|---:|---:|
| 1 | 0 | 1.000 | 0.3000 |
| 500 | 499 | 0.501 | 0.1503 |
| 501 | 500 | 0.500 | 0.1500 |
| 1,000 | 999 | 0.001 | 0.0003 |
| After sampling | 1,000 | 0.000 | 0.0000 |

### Environment and local changes

The upstream commit is `517467a34909512a92d6e3139df54891957560de`. The working branch is `replication/1000-episodes`. The separate Qlib source checkout used for the official download command is `54355232463878d2eebb91fe0ee5fa7fa1f5976c`. PDM 2.29.8 installed all 245 locked dependencies and the local project in Python 3.11.13. The package compatibility check passed. The environment uses PyTorch 2.4.0+cu121, torchvision 0.19.0+cu121, torchaudio 2.4.0+cu121, torchgfn 1.2.1, PyTorch Geometric 2.6.1, pyqlib 0.9.6, NumPy 2.3.2 and pandas 2.3.1. Each NVIDIA A100-SXM4-80GB passed a CUDA RGCN forward/backward test with driver 580.178.04. Both entry points and Qlib’s compiled rolling extension imported.

The training and evaluation scripts accept `--qlib_path` or `QLIB_PATH` and a start date for the shorter CSI1000 history. The loader chooses the region from the instrument and uses one Qlib worker per process, matching the shared CPU allocation. It keeps the exchange calendar and the six named feature positions even when a feature is missing for an entire session. A bounds check prevents negative-index wraparound or a truncated forward window. Evaluation records the dates, daily correlations, full-precision metrics and test return series for each window. The runner can read a node-local copy of the same audited providers through `ALPHASAGE_DATA`.

## Reproduce

The existing workspace contains the replication branch. To reproduce in a new, empty directory, clone that local branch, then install the official lock. The ancestor check verifies the upstream revision.

```bash
git clone --branch replication/1000-episodes /network/scratch/z/zhangya/gfn/AlphaSAGE AlphaSAGE
git -C AlphaSAGE merge-base --is-ancestor 517467a34909512a92d6e3139df54891957560de HEAD
git clone https://github.com/microsoft/qlib.git qlib-upstream
git -C qlib-upstream checkout 54355232463878d2eebb91fe0ee5fa7fa1f5976c
cd AlphaSAGE
uv venv --python python3.11 .venv
uvx --python python3.11 pdm@2.29.8 install --frozen-lockfile
uv pip check --python .venv/bin/python
```

Prepare the two regional data providers and the CSI1000 membership overlay. You can then evaluate the saved pools directly. For a fresh training run, use another checkout and move its archived `data/gfn_logs` directory aside before running the four training commands. The upstream logger appends TensorBoard events when it reuses a directory. Each command takes a physical GPU index. Runs on different GPUs may overlap. [Provider preparation](DATA.md)

```bash
bash replication/run.sh train csi300 0
bash replication/run.sh train csi500 1
bash replication/run.sh train csi1000 0
bash replication/run.sh train sp500 1
bash replication/run.sh eval csi300 0
bash replication/run.sh eval csi500 1
bash replication/run.sh eval csi1000 0
bash replication/run.sh eval sp500 1
bash replication/run.sh eval sp500 1 2016
```

Use `eval-checked` in place of `eval` in the five evaluation commands to reproduce the numerical check. Its results are written under `results/checked/`.

The replication branch contains the two model checkpoints, two pool JSONs and TensorBoard scalar history for each market. Evaluation reads the final pool and writes its own directory under `results/`. The workspace also retains raw training and evaluation output in `logs/`. [CSI1000 pool](data/gfn_logs/pool_50/gfn_gnn_csi1000_50_0-0.01-1.0-1.0-1.0-0.3-linear-0.0/pool_999.json) · [CSI500 pool](data/gfn_logs/pool_50/gfn_gnn_csi500_50_0-0.01-1.0-1.0-1.0-0.3-linear-0.0/pool_999.json) · [CSI300 pool](data/gfn_logs/pool_50/gfn_gnn_csi300_50_0-0.01-1.0-1.0-1.0-0.3-linear-0.0/pool_999.json) · [S&P 500 pool](data/gfn_logs/pool_50/gfn_gnn_sp500_50_0-0.01-1.0-1.0-1.0-0.3-linear-0.0/pool_999.json)

All five released-configuration evaluations were replayed from the saved pools. Every daily IC, RankIC, return and reported aggregate matched the first execution exactly. The commands below check the 20-session label against the provider’s named price rows, perturb future bars to test factor causality, and reconstruct both comparison tables from the dated outputs.

```bash
export PYTHONPATH=.:src OMP_NUM_THREADS=1
for market in csi300 csi500 csi1000 sp500; do
    case "$market" in
        csi1000) provider=cn-study ;;
        sp500) provider=us ;;
        *) provider=cn ;;
    esac
    .venv/bin/python replication/verify_run.py "$market" "../market-data/$provider" > "results/$market-run.json"
done
.venv/bin/python replication/summarize.py > results/comparison.json
.venv/bin/python replication/summarize.py --checked > results/checked/comparison.json
```
