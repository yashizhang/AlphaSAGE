# AlphaSAGE reward, replay, and pair experiments

The initial extension study compared five independent methods with a matched CSI1000 baseline at seed 0 and 1,000 fresh formula attempts. We chose CSI1000 because it had the highest validation RankIC in the existing replication under both evaluator settings. The current results report features M5 and B0 from the 10,000-attempt CSI1000 continuation. It retains the original mining and validation windows and uses the 2023 slices of the CSI500 transfer and CSI1000 tests. The report focus was selected after review of the annual scores. [Results](RESULTS.md) · [Replication](REPLICATION.md) · [AlphaSAGE paper](https://arxiv.org/abs/2509.25055) · [Released code](https://github.com/BerkinChen/AlphaSAGE)

## Matched design

| Setting | Value |
|---|---|
| Data | Existing audited CSI1000 membership and Qlib prices |
| Mining signal dates | March 31, 2015 through December 2, 2016, 412 sessions |
| Label | Adjusted close return from signal day to trading session 20 days later |
| Validation | January 4 through December 3, 2021, 223 signal days |
| Original test window | January 4, 2022 through December 31, 2024, 726 signal days |
| Selected evaluation windows | CSI500 transfer and CSI1000, January 3 through December 29, 2023, 242 signal days each |
| Pool capacity | 50 formula slots |
| Expression grammar | Original operators, features, constants and rolling windows. Each formula uses at most 19 actions after the start token |
| Policy | Original two-layer RGCN with hidden dimension 128 and the original policy-head construction |
| Optimizer | Adam at 0.0001, entropy coefficient 0.01, temperature 1 and seed 0 |
| Updates | One update per 64 fresh formula attempts, 15 through attempt 1,000 and 156 through attempt 10,000 |
| Initial checkpoints | 100, 250, 500, 750 and 1,000 attempts, including 50, 125, 250, 375 and 500 completed pairs in M5 |

Mining and validation omit the last 20 signal dates of their calendar periods so every label used in those stages matures within its period. The expanding combiner fits only returns available on each forecast date, preserving the released evaluator's lag of 21 sessions before the exclusive fit endpoint. Test forecasts use the original replication's test signal dates and their realized forward labels. The signed daily Spearman correlation is averaged over dates. The information ratios divide the daily mean by its sample standard deviation. [Data provenance](DATA.md) · [Settings](configs/extension_study.json)

B0 uses the original absolute mean daily IC, structural consistency bonus and pairwise novelty. The structural reward uses the same three-neighbor search, temperature and consistency loss, with reference embeddings stored when factors enter the pool. Fresh structural rewards use the pool immediately after the admission decision, as in the released loop. The linear schedules for structural and novelty weights are $1-t/1000$ and $0.3(1-t/1000)$, where $t$ counts completed fresh attempts before scoring.

The released pool returned novelty 1 on a hard correlation rejection. The matched runs give zero quality and novelty to hard duplicates, identified by an exact pool expression match or absolute mean daily pairwise correlation above 0.99. The 0.30 admission-correlation threshold and absolute-IC replacement criterion remain part of single-factor admission. Degenerate candidates receive the positive reward floor. Factor outputs use daily cross-sectional normalization with non-finite standardized exposures set to zero. The original factor expression is evaluated once per scoring call and reused for quality and structural consistency. [Pool scoring](src/alpha_gfn/alpha_pool.py) · [Study rewards](src/alpha_gfn/experiment.py)

The fixed seed samples one terminal trajectory at a time. Each optimizer batch reuses its sampled actions and masks and computes trajectory balance under the current policy. The batched loss was checked against the one-trajectory evaluator and produced nonzero policy gradients. Every result records attempts, syntax-valid expressions, expression evaluations, nonconstant valid expressions, distinct formulas, trajectory balance loss, and elapsed mining wall time. An attempt whose grammar never produces a terminal expression still counts toward the budget.

## Reproduce the selected M5 evaluation

The repository bundles the final M5 and B0 formula pools from the CSI1000 continuation. The evaluation reads the selected markets and test dates from the configuration and verifies both pool fingerprints. It uses the original CSI1000 validation window and scores the selected 2023 slices from the original expanding forecast sequences. [Evaluation configuration](configs/m5_2023.json) · [Pool provenance](results/m5-2023/pools/provenance.json)

```bash
PYTHONPATH=.:src .venv/bin/python scripts/evaluate_m5_2023.py --data ../market-data
```

## M1 · Quality-dependent auxiliary rewards

The terminal reward is $e^{-10}+q(1+\lambda S+\eta N)$. The additive baseline floors $q+\lambda S+\eta N$ at $e^{-10}$. M1 uses the same $q$, structural consistency $S$, pairwise novelty $N$, schedules and admission decision. We record weak candidates with $|\mathrm{IC}|<0.015$ and raw weighted auxiliary reward above 0.10 to measure how often the auxiliary terms favor weak candidates.

## M2 · Temporal stability

The 412 mining days are divided into 138, 137 and 137 chronological signal days. Each block score $\rho_i$ is the mean signed Pearson IC from the daily IC tensor already computed for the candidate. The reward substitutes $\max(0,|\operatorname{mean}(\rho)|-0.5\operatorname{sd}(\rho))$ for $q$, using population standard deviation over the three blocks. Admission continues to use the original absolute mean IC. Sign reversals are counted when at least one block mean is positive and one is negative. Individual validation factor RankIC is oriented by the sign of its mining RankIC when measuring degradation.

## M3 · Replay

The first 64 fresh trajectories form a warm-up batch. Each later 64-attempt interval uses 32 randomly drawn fresh trajectories, 16 uniform replay draws and 16 draws weighted by the last recorded reward. High-reward sampling uses replacement. Uniform sampling uses replacement only when the FIFO buffer has fewer than 16 entries. The CPU buffer has capacity 256 and stores terminal expressions, action sequences, original masks, signed daily ICs, and normalized outputs for usable expressions.

At an update, the selected replay trajectories are scored against the current pool and current auxiliary weights. The encoder recomputes query embeddings and both policy log probabilities. Historical pool embeddings follow the baseline's insertion-time convention. Rewards are refreshed once per distinct replay draw before trajectory balance. All freshly generated candidates still pass through discovery and admission. Replay itself has read-only access to the pool and reuses cached expression evaluations. Thus B0 and M3 both have 15 optimizer updates, 64 samples per update and a 1,000-attempt discovery budget.

## M4 · Whole-pool novelty

We vectorize the normalized rectangular factor-output panel with a common observation layout. Missing standardized exposures contribute zero. The signed Gram matrix $G=F^\mathsf{T}F/n$ is cached across candidates. A membership change retains the unaffected entries and computes dot products for new rows and columns.

For $b=F^\mathsf{T}z/n$, $a=z^\mathsf{T}z/n$ and $\delta=10^{-5}\operatorname{mean}(\operatorname{diag}(G))$, we solve $(G+\delta I)w=b$. Novelty is the clipped residual fraction $(a-2w^\mathsf{T}b+w^\mathsf{T}Gw)/(a+10^{-12})$. A valid nonconstant first candidate receives novelty 1. Single-factor admission keeps the B0 pairwise filters. The diagnostic measures the signed correlation between candidates and the pool before admission.

## M5 · Conditional pairs

The grammar exposes the original completion decision as a separator after the first expression and adds a final exit action after the second. The first expression is kept in the state, the grammar restarts from an empty stack, and the second expression's representation is added to half of the first expression's representation before the shared policy head. The two expressions use the original token vocabulary and length cap independently. Scoring happens at completion of the pair, regardless of the first expression's standalone IC.

The ridge utility fits on the first 254 usable CSI1000 mining dates and scores on the last 138. We purge the 20 intervening dates, so every fit label matures before the first score date. The fit ends on signal date April 12, 2016 and scoring starts May 12, 2016. Utility is negative MSE on normalized returns with a fixed ridge penalty of $10^{-4}$. The same finite-target mask is used for all candidates in each block. We cache the reference-pool covariance and target cross-products and keep up to 64 recently computed symbolic outputs.

For each pair, four fits use the same snapshot $C$, yielding $U(C)$, $U(C+f)$, $U(C+g)$ and $U(C+f+g)$. The reward is $10^{-10}+\max(0,\Delta_{fg})\max(0,\Delta_{fg}-\Delta_f-\Delta_g)$. An exact formula overlap yields the floor. A pair with positive joint utility can enter together regardless of standalone IC or the 0.30 correlation filter. At capacity, a replacement must improve utility relative to the existing pool and evicts both members of one group. Each pair consumes two slots.

The downstream combiner is the same expanding linear regression for every method. For M5, screening uses the daily RankIC and RankICIR of each group's two-factor signal, with coefficients from the early mining ridge fit. A selected group supplies both columns to the regression and counts for two of the 20 factor slots. Single-factor runs use the original individual thresholds of 0.015 and 0.15. The checked evaluator uses prefix cross-products for well-conditioned solves and QR compression with minimum-norm SVD for ill-conditioned group fits. A direct-solver cross-check on the CSI1000 validation pools agreed within $10^{-7}$ mean RankIC. [Evaluator](scripts/evaluate_extensions.py) · [Pair implementation](src/alpha_gfn/pairs.py)

The preliminary archive search used the archived CSI1000 checkpoint expressions and available add, reject and eviction log records. It scored pairs with the same purged mining split and an empty reference set, ranked them by positive mining interaction with positive joint utility, and checked their fixed fitted coefficients on 2021 data. [Archive diagnostic](results/extensions/archive-interactions.json)

## Reproduce

Use the locked Python environment and audited providers from the replication. Run these commands from the AlphaSAGE directory. Each mining command uses one GPU and automatically resumes from its own latest checkpoint. The wrapper runs an isolated smoke test before each full first-stage run. [Replication setup](REPLICATION.md#reproduce)

```bash
export PYTHONPATH=.:src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p logs/extensions results/extensions
CUDA_VISIBLE_DEVICES=0 bash scripts/run_extension.sh csi1000 M1 &
CUDA_VISIBLE_DEVICES=1 bash scripts/run_extension.sh csi1000 M2 &
for method in B0 M3 M4 M5; do
    sbatch --wait -J "as-csi1000-$method" -p unkillable,long --gres=gpu:a100l:1 \
        -c 2 --mem=16G -t 00:35:00 --requeue -o 'logs/extensions/slurm-%x-%j.log' \
        scripts/run_extension.sh csi1000 "$method" &
done
wait

.venv/bin/python scripts/interaction_archive.py --provider ../market-data/cn-study \
    --output results/extensions/archive-interactions.json
.venv/bin/python scripts/evaluate_extensions.py csi1000 --split validation
.venv/bin/python scripts/verify_extensions.py csi1000 --record-selection
.venv/bin/python scripts/evaluate_extensions.py csi1000 --split test
.venv/bin/python scripts/diagnose_extensions.py csi1000
.venv/bin/python scripts/verify_extensions.py csi1000
.venv/bin/python scripts/plot_extensions.py csi1000
```

The first-stage selection decision uses final validation RankIC strictly above B0. The test evaluation starts after recording this decision. The selection record fingerprints the six pools and the configuration. [Selection record](results/extensions/csi1000/selection.json)

## Requested continuation to 10,000 attempts

The continuation starts from the full `checkpoints/extensions/csi1000/<method>/resume.pt` at 1,000 attempts. In particular, the comparison baseline is the matched B0 checkpoint at `checkpoints/extensions/csi1000/B0/resume.pt`. It contains both policy heads, the optimizer, the pool, random number generator state and the pending batch. The historical replication's exported `model_999.pt` contains forward-policy weights and has its own archived pool. Each continuation records the source checkpoint, policy and pool hashes in its own `continuation.json`. An interrupted CUDA replay probe recovered the same formulas and pool, with maximum policy-parameter difference of $5.96\times10^{-8}$. The local probe log is `logs/extensions/csi1000/resume-numerical-check.log`. [Selected pool provenance](results/m5-2023/pools/provenance.json)

The first 1,000 attempts keep their original schedule. From attempt 1,001 the continuation uses $1-t/10000$ for the structural weight and $0.3(1-t/10000)$ for novelty. The weights restart at 0.90 and 0.27, then decay toward zero. The common schedule keeps the reward interventions active through the longer run. M5 continues with its pair reward, and retains 5,000 total pairs at 10,000 attempts. The original pending batch resumes, yielding 156 optimizer updates in total.

```bash
mkdir -p logs/extensions-10000
CUDA_VISIBLE_DEVICES=0 bash scripts/run_extension.sh csi1000 B0 --continuation &
CUDA_VISIBLE_DEVICES=1 bash scripts/run_extension.sh csi1000 M5 --continuation &
for method in M1 M2 M3 M4; do
    sbatch --wait -J "as10k-csi1000-$method" -p unkillable,long --gres=gpu:a100l:1 \
        -c 2 --mem=12G -t 00:48:00 --requeue -o 'logs/extensions-10000/slurm-%x-%j.log' \
        scripts/run_extension.sh csi1000 "$method" --continuation &
done
wait

.venv/bin/python scripts/evaluate_extensions.py csi1000 --continuation --split validation
.venv/bin/python scripts/evaluate_extensions.py csi1000 --continuation --split test
.venv/bin/python scripts/verify_extensions.py csi1000 --continuation
.venv/bin/python scripts/plot_extensions.py csi1000 --continuation
```

Evaluate after the Slurm jobs finish. The continuation uses the same CSI1000 validation and test dates, 50-slot pool capacity and adaptive evaluation settings. The test command evaluates only the final 10,000-attempt pools. The 1,000-attempt checkpoints and results stay in their existing directories. [Continuation settings](configs/extension_10000.json)

## Cross-market and date-window checks

For date robustness, score the frozen CSI1000 continuation on 2018–2020 and 2025, and aggregate the existing 2022–2024 forecasts by calendar year. For portability, score the same six CSI1000 pools on CSI300, CSI500, and the S&P 500 in 2022–2024. Use each target market's existing price and membership provider and an expanding local fit. M5's pair groups and screening coefficients stay part of the frozen pool. [Data provenance](DATA.md)

For local discovery, run `bash scripts/run_extension.sh MARKET METHOD` once per market and method, with the same seed-0 settings and 1,000-attempt budget, for `MARKET` in `csi300 csi500 sp500` and `METHOD` in `B0 M5`. Score the saved pools in 2018–2020 and 2022–2024. Run the following from the repository root with the environment variables from the earlier reproduction commands.

```bash
.venv/bin/python scripts/evaluate_robustness.py csi1000 --budget 10000 --window 2018-01-01 2020-12-31
.venv/bin/python scripts/evaluate_robustness.py csi1000 --budget 10000 --window 2025-01-01 2025-12-31

for market in csi300 csi500 sp500; do
    .venv/bin/python scripts/evaluate_robustness.py "$market" --source-market csi1000 --budget 10000
    .venv/bin/python scripts/evaluate_robustness.py "$market" --budget 1000 --methods B0 M5
    .venv/bin/python scripts/evaluate_robustness.py "$market" --budget 1000 --methods B0 M5 --window 2018-01-01 2020-12-31
done

.venv/bin/python scripts/summarize_robustness.py
```

The summary verifies pool hashes, matched forecast dates and target counts, finite predictions, and label availability. [Robustness results](RESULTS.md#robustness-across-dates-and-markets)
