# AlphaSAGE M5 on CSI500 and CSI1000 in 2023

M5, the conditional factor-pair method, improved mean test RankIC over B0 by **0.03131 on CSI500** and **0.00819 on CSI1000** in the selected 2023 windows. The comparison uses the saved 10,000-attempt CSI1000 pools for both stock universes. [Selected evaluation](results/m5-2023/summary.json) · [Annual results](results/robustness/comparison.json)

## Training and validation

Both pools were mined on CSI1000 at seed 0. The mining signal dates were March 31, 2015 through December 2, 2016, with 412 sessions and 20-trading-day forward-return labels realized by December 30, 2016. Each run had 10,000 total formula attempts and 156 optimizer updates. M5 generated 5,000 pairs. Both final pools occupied 50 formula slots. [Continuation audit](results/extensions-10000/csi1000/audit.json)

Validation uses the same CSI1000 window from January 4 through December 3, 2021, with 223 signal days. B0 scored **0.07928** validation RankIC and M5 scored **0.08362**. [Validation results](results/extensions-10000/csi1000/summary.json) · [Methods](METHOD.md)

## Selected 2023 evaluation

Both evaluations cover January 3 through December 29, 2023, with 242 signal days each. CSI1000 uses the formulas in their source universe. On CSI500, the same formulas and M5 pair groups are applied to CSI500 stocks. The expanding combiner estimates weights from returns available before each forecast in the evaluation universe.

| 2023 test universe | B0 RankIC | M5 RankIC | Δ RankIC | Relative Δ | B0 RankICIR | M5 RankICIR |
|---|---:|---:|---:|---:|---:|---:|
| CSI500 · transferred pools | 0.05240 | **0.08371** | **+0.03131** | +59.8% | 0.5237 | 0.6667 |
| CSI1000 · source universe | 0.11998 | **0.12817** | **+0.00819** | +6.8% | 0.9023 | 0.8200 |

The decision to feature M5 and these 2023 windows followed review of the annual scores. The gains are retrospective, one-seed results for the selected windows. On the pooled 2022–2024 test, M5 scored 0.07245 against B0's 0.06710 on CSI500 transfer and 0.10205 against B0's 0.10477 on CSI1000. [Full date and market comparison](results/robustness/comparison.json) · [CSI1000 test results](results/extensions-10000/csi1000/test-comparison.json)

## Full experiment record

### CSI1000 at 1,000 fresh formula attempts

None of the five extensions improved ensemble validation or test RankIC over the matched B0 run. M1, M2 and M4 learned different policy weights and returned the same formulas and pools as B0 at every measured budget. M3 discovered more unique formulas and a stronger best training factor, with lower ensemble RankIC. M5 admitted pairs that the original filters would reject, but their interactions rarely carried over into 2021. This is a one-seed experiment. [Full-precision results](results/extensions/csi1000/summary.json) · [Methods](METHOD.md)

| Method | Val RankIC | Test RankIC | Δ RankIC (test) | Test RankICIR | Unique formulas | Mining GPU-hours |
|---|---:|---:|---:|---:|---:|---:|
| B0 · AlphaSAGE | 0.07833 | 0.10422 | 0.00000 | 0.9112 | 206 | 0.0332 |
| M1 · Quality-dependent rewards | 0.07833 | 0.10422 | 0.00000 | 0.9112 | 206 | 0.0339 |
| M2 · Temporal stability | 0.07833 | 0.10422 | 0.00000 | 0.9112 | 206 | 0.0343 |
| M3 · Replay | 0.07684 | 0.08404 | −0.02018 | 0.7079 | 216 | 0.0340 |
| M4 · Whole-pool novelty | 0.07833 | 0.10422 | 0.00000 | 0.9112 | 206 | 0.0319 |
| M5 · Conditional pairs | 0.07033 | 0.09525 | −0.00897 | 0.7796 | 230 | 0.0414 |

M3 changed validation RankIC by −0.00149 (−1.90%) and test RankIC by −19.36% relative to B0. M5 changed validation RankIC by −0.00800 (−10.21%) and test RankIC by −8.61%. The other three relative differences were 0%. All runs used seed 0, 1,000 fresh formula attempts and 15 optimizer updates. M5 generated 500 pairs. [Validation selection record](results/extensions/csi1000/selection.json) · [Run audit](results/extensions/csi1000/audit.json)

| Method | Val IC | Val ICIR | Val RankICIR | Test IC | Test ICIR | Expression evaluations | Valid attempts | Final pool | Mean action tokens | Mining seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | 0.04511 | 0.4671 | 0.7797 | 0.08538 | 0.7074 | 284 | 251 | 44 | 6.17 | 119.4 |
| M1 | 0.04511 | 0.4671 | 0.7797 | 0.08538 | 0.7074 | 284 | 251 | 44 | 6.17 | 122.0 |
| M2 | 0.04511 | 0.4671 | 0.7797 | 0.08538 | 0.7074 | 284 | 251 | 44 | 6.17 | 123.6 |
| M3 | 0.04595 | 0.4637 | 0.7795 | 0.07383 | 0.6017 | 281 | 249 | 47 | 6.33 | 122.5 |
| M4 | 0.04511 | 0.4671 | 0.7797 | 0.08538 | 0.7074 | 284 | 251 | 44 | 6.17 | 115.0 |
| M5 | 0.03220 | 0.2620 | 0.5165 | 0.06949 | 0.6000 | 270 | 254 | 26 | 6.37 | 148.9 |

Unique formulas in the primary table are distinct expressions with usable nonconstant outputs. B0, M1, M2 and M4 completed 239 distinct syntactic expressions before data-quality checks. M3 completed 248 and M5 completed 267. M5 reused cached symbolic outputs, so the evaluated count can be smaller than the number of valid attempts plus degenerate attempts. B0 recorded 95 hard duplicate rejections with zero novelty. GPU-hours are elapsed mining-loop time on one A100 per run, including checkpoint writes within the loop. Queue time, data loading, smoke tests, evaluation and two aborted 100-attempt starts during a logging fix are outside those timings. [Mining summaries](results/extensions/csi1000/summary.json) · [Run audit](results/extensions/csi1000/audit.json)

#### Discovery curves

M5 led at 100 attempts with 0.07526 validation RankIC. The B0 pool reached 0.08040 at 250 attempts and ended at 0.07833. M3 and M5 finished below B0 at every checkpoint after 100 attempts. [RankIC by fresh attempts](plots/csi1000/rankic-budget.png) · [RankIC by symbolic evaluations](plots/csi1000/rankic-evaluations.png) · [RankIC by mining wall time](plots/csi1000/rankic-wall-time.png)

#### Mechanism checks

- **M1.** The 40 weak valid attempts with absolute mining IC below 0.015 included 26 with raw weighted auxiliary reward above 0.10 in both B0 and M1. M1 multiplied those auxiliary terms by quality, but the seed produced the same formula sequence and final exposures. [Quality and auxiliary reward](plots/csi1000/m1-quality-auxiliary.png) · [Individual IC and RankIC distributions](plots/csi1000/m1-factor-quality.png)
- **M2.** Forty-five of 251 valid attempts had signed mean ICs of both signs across the three mining blocks. The final M2 pool had average sign-oriented validation RankIC of 0.02089, mean absolute validation RankICIR of 0.3141, and mean mining-to-validation RankIC decline of 0.01582. Those figures matched B0. [Temporal stability](plots/csi1000/m2-temporal-stability.png) · [Factor diagnostics](results/extensions/csi1000/M2/diagnostics.json)
- **M3.** Replay used 448 previously evaluated trajectories across 14 mixed batches. Its final recorded buffer held 256 trajectories and 227 distinct formulas. Replay raised the best absolute mining IC from 0.11421 to 0.12568 and the number of unique valid formulas from 206 to 216. Its final-pool average sign-oriented validation factor RankIC rose from 0.02089 to 0.02260 while the ensemble fell. [Replay diagnostics](plots/csi1000/m3-replay.png) · [Factor diagnostics](results/extensions/csi1000/M3/diagnostics.json)
- **M4.** The 44-factor pool had effective rank 38.06, condition number 174.92, and mean absolute pairwise correlation 0.02471, matching B0. A linear combination constructed from those actual factors had maximum absolute mean daily pairwise correlation 0.139 and residual energy fraction $3.49\times10^{-10}$. The span reward detected redundancy in that combination. Seventeen of 44 admissions improved the training-side ridge utility when evaluated incrementally. [Projection and admission diagnostics](plots/csi1000/m4-subspace.png)
- **M5.** Of 500 pairs, 34 contained two usable expressions, 33 had a distinct joint utility evaluation, and 13 were admitted. Twelve admitted pairs would have failed the original standalone or mutual-correlation filters. Seven scored pairs showed positive joint utility and interaction in training. One of those also met both conditions on validation with the training fits held fixed. The final 26-column pool had effective rank 14.53, mean absolute pairwise correlation 0.2990, and condition number $4.73\times10^8$. The preliminary archive search scored 3,160 pairs, with 962 positive on both training criteria and zero of its top 20 positive on both validation criteria. [Interaction diagnostics](plots/csi1000/m5-pair-interaction.png) · [Pair diagnostics](results/extensions/csi1000/M5/diagnostics.json) · [Archive search](results/extensions/archive-interactions.json)

#### Representative expressions

| Run | Expression | Observed evidence |
|---|---|---|
| B0, M1, M2, M4 | `Div(-0.01,TsWMA(TsDiv($volume,30),40))` | Mining RankIC −0.06243 and validation RankIC −0.06998 |
| M3 | `Sign(Mul(Div(0.01,TsSum(TsPctChange($open,40),20)),1.0))` | Mining RankIC −0.02910 and validation RankIC −0.08889 |
| M5 | `Rank(Rank(Sub(Less($close,-5.0),Div($close,30.0))))` and `Add(Greater(30.0,TsMinMaxDiff(Pow($high,10.0),40)),TsMin($volume,50))` | Joint utility gain of 0.000249 on the later mining block and 0.000309 in 2021. Interaction fell from 0.0000823 to 0.0000156 |

The strongest M5 training interaction paired `TsEMA($volume,50)` with a conditional volume expression. Their mining correlation was 0.629 and the interaction was 0.000674. The interaction was −0.000306 in 2021 even though the pair's joint utility stayed positive. [Full persistence diagnostics](results/extensions/csi1000/M5/diagnostics.json)

#### Interpretation at the initial budget

The validation gate selected zero methods for cross-market confirmation, pair controls or a combined reward. Replay changed what the policy found and improved individual-factor diagnostics, but its ensemble loss makes it a lower priority for follow-up under this budget. M4 confirmed the geometric motivation while leaving the mined pool unchanged. The current M5 interaction reward is the lowest priority for another small-budget run given the low usable-pair rate and weak persistence across the two interaction checks.

### CSI1000 continuation to 10,000 total attempts

M5 reached **0.08362 validation RankIC**, up **0.00434 (+5.48%)** from the resumed B0. M4 reached **0.07971**, up **0.00043 (+0.54%)**. M1, M2 and M3 finished below B0 on mean validation RankIC. All six runs reached 10,000 total fresh attempts, 156 optimizer updates and a 50-factor pool. M5 generated 5,000 pairs. The continuation comparison uses the same 223 validation dates and adaptive combiner as the 1,000-attempt study. [Continuation summary](results/extensions-10000/csi1000/summary.json) · [Validation checkpoint curves](plots/csi1000/continuation-validation.png)

| Method | Val RankIC at 1,000 | Val RankIC at 10,000 | Δ vs resumed B0 | Relative Δ | Val RankICIR | Expression evaluations | Unique formulas | Total mining GPU-hours |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | 0.07833 | 0.07928 | 0.00000 | 0.00% | 0.6505 | 5,023 | 3,323 | 0.3052 |
| M1 | 0.07833 | 0.06114 | −0.01814 | −22.88% | 0.6675 | 4,370 | 2,949 | 0.3060 |
| M2 | 0.07833 | 0.06580 | −0.01348 | −17.01% | 0.5960 | 4,911 | 3,311 | 0.3019 |
| M3 | 0.07684 | 0.06993 | −0.00935 | −11.79% | 0.7954 | 2,275 | 1,410 | 0.3732 |
| M4 | 0.07833 | 0.07971 | +0.00043 | +0.54% | 0.6483 | 5,000 | 3,402 | 0.2922 |
| M5 | 0.07033 | 0.08362 | +0.00434 | +5.48% | 0.5713 | 3,138 | 2,387 | 0.4101 |

The comparison baseline resumed from `checkpoints/extensions/csi1000/B0/resume.pt`, including the optimizer, pool, random states, and 40 pending trajectories. Each extension resumed its corresponding full checkpoint. The first resumed attempt used structural and novelty weights of 0.90 and 0.27, which decayed on the 10,000-attempt schedule. The audit verified the input checkpoint hashes and matched each continuation's first 1,000 attempts to its original run. Direct regression agreed with the reported final validation RankIC within $4.5\times10^{-8}$ for B0 and exactly for M5. [B0 provenance](results/m5-2023/pools/provenance.json) · [Continuation audit](results/extensions-10000/csi1000/audit.json) · [Schedule](METHOD.md#requested-continuation-to-10000-attempts)

M5 led B0 at 5,000, 7,500 and 10,000 attempts, peaking at 0.08672 validation RankIC at 7,500. Its 10,000-attempt advantage came with a lower validation RankICIR and 34% more mining GPU-hours. Fifty-four of 58 admissions would have failed the original filters. Nine of the 32 positive training interactions with positive joint utility met both criteria on validation. M4's final improvement was smaller than its variation across checkpoint budgets. Its mining-pool effective rank rose from 47.23 to 47.91 and its condition number fell from 7.09 to 4.20 relative to B0. [Pair diagnostics](results/extensions-10000/csi1000/M5/diagnostics.json) · [Subspace diagnostics](results/extensions-10000/csi1000/M4/diagnostics.json) · [B0 diversity](results/extensions-10000/csi1000/B0/diversity.json)

#### Held-out test at 10,000 total attempts

The six final pools were evaluated on the same 726 CSI1000 signal days from January 4, 2022 through December 31, 2024. The test pools match the validation checkpoints. All six regressions used only available labels and returned finite forecasts for every observable target. [Full-precision test comparison](results/extensions-10000/csi1000/test-comparison.json)

| Method | Test RankIC at 1,000 | Test RankIC at 10,000 | Δ vs 10,000 B0 | 10,000 test RankICIR |
|---|---:|---:|---:|---:|
| B0 | 0.10422 | **0.10477** | 0.00000 | 0.7856 |
| M1 | 0.10422 | 0.09549 | −0.00927 | 0.9326 |
| M2 | 0.10422 | 0.09815 | −0.00662 | 0.7777 |
| M3 | 0.08404 | 0.08808 | −0.01669 | 0.8033 |
| M4 | 0.10422 | 0.09570 | −0.00907 | 0.7466 |
| M5 | 0.09525 | 0.10205 | −0.00272 | 0.6824 |

B0 led the held-out test. M5 was the strongest extension by mean test RankIC and improved by 0.00680 over its own 1,000-attempt test result. Its validation lead over B0 reversed on test. M1 had the highest test RankICIR and lower mean RankIC than B0. Both budgets use one seed.

The paper reports 0.096 CSI1000 test RankIC and 0.736 RankICIR. B0, M2 and M5 exceeded the paper's RankIC numerically. The paper takes the absolute value of mean RankIC, and all six local means are positive. The nominal test years align. The local study uses a different data vintage and a shorter mining window, so the paper's result is a reference and the matched B0 measures each extension's gain. [AlphaSAGE Paper, Table 1](https://arxiv.org/html/2509.25055v3#S4.T1) · [Metric definitions](https://arxiv.org/html/2509.25055v3#A4.SS1) · [Local data and method](METHOD.md)

### Robustness across dates and markets

#### Different dates on CSI1000

The same six 10,000-attempt pools were scored in 2018–2020 and 2025. The expanding combiner used the realized returns available on each forecast date. The calendar-year rows for 2022–2024 come from the existing test predictions. [Verified daily aggregation](results/robustness/comparison.json)

| Test period | Days | B0 | M1 | M2 | M3 | M4 | M5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2018–2020 | 730 | 0.10907 | **0.11685** | 0.10017 | 0.10931 | 0.10435 | 0.08815 |
| 2022 | 242 | **0.12277** | 0.11256 | 0.11837 | 0.10676 | 0.11585 | 0.11263 |
| 2023 | 242 | 0.11998 | 0.09956 | 0.10487 | 0.09402 | 0.10851 | **0.12817** |
| 2024 | 242 | 0.07155 | **0.07436** | 0.07121 | 0.06346 | 0.06274 | 0.06534 |
| 2025 | 243 | 0.08762 | **0.09863** | 0.08738 | 0.09562 | 0.08894 | 0.07447 |

M5 led in 2023 and trailed B0 in the other displayed windows. M1 beat B0 by 0.00778 in 2018–2020 and by 0.01101 in 2025. The same M1 pool scored 0.00927 below B0 on the original 2022–2024 test. [Original 10,000-attempt test](results/extensions-10000/csi1000/test-comparison.json)

#### Transfer the already-mined 10,000-attempt pools

The 10,000-attempt pools were mined on CSI1000. Their formulas and M5 pair groups were frozen, while the expanding combiner fitted weights using each target market's available returns. The test window is 2022–2024. [Transfer outputs](results/robustness/)

| Method | CSI300 RankIC | CSI500 RankIC | S&P 500 RankIC |
|---|---:|---:|---:|
| B0 | **0.09134** | 0.06710 | −0.00499 |
| M1 | 0.08011 | **0.07446** | −0.00423 |
| M2 | 0.08386 | 0.05937 | 0.00157 |
| M3 | 0.06248 | 0.04978 | 0.00045 |
| M4 | 0.09072 | 0.06198 | **0.00364** |
| M5 | 0.04141 | 0.07245 | −0.02393 |

M5 transferred better than B0 on CSI500 by 0.00535, where M1 had the highest mean RankIC. M5 transferred poorly to CSI300 and the S&P 500. The S&P 500 transfer scores clustered near zero for B0 and M1–M4.

#### Mine new pools on each market

B0 and M5 each received 1,000 fresh attempts, seed 0 and a 50-slot pool on each target market. M5 used 500 pairs. Each market used its own 2010–2016 mining history with the final 20 signal dates purged. The same locally mined pools were evaluated in both test windows. [Cross-market recipe](METHOD.md#cross-market-and-date-window-checks) · [Full-precision comparison](results/robustness/comparison.json)

| Market | 2018–2020 B0 | 2018–2020 M5 | 2022–2024 B0 | 2022–2024 M5 |
|---|---:|---:|---:|---:|
| CSI300 | **0.07603** | 0.03453 | **0.08206** | 0.06068 |
| CSI500 | **0.07779** | 0.05076 | **0.08799** | 0.08327 |
| S&P 500 | −0.00268 | **0.02164** | **−0.00365** | −0.03363 |

Locally mined M5 trailed B0 across all three markets in 2022–2024. The S&P 500 result was sensitive to the window, with a gain of 0.02432 in 2018–2020 and a loss of 0.02998 in 2022–2024. The two types of tests answer different questions. The 10,000-attempt experiment measures portability of existing formulas, and the 1,000-attempt experiment measures discovery after mining on the target market. Both use one seed.
