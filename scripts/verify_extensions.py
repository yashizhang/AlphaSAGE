"""Verify methods and the evidence in a completed AlphaSAGE experiment matrix."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from gfn.samplers import Sampler

from alphagen.utils.correlation import _rank_data
from alpha_gfn.config import CONSTANTS, DELTA_TIMES, FEATURES, OPERATORS
from alpha_gfn.env.core import GFNEnvCore
from alpha_gfn.experiment import REWARD_FLOOR, batch_loss, pack, temporal_quality
from alpha_gfn.interaction import moments, training_blocks
from alpha_gfn.modules import SequenceEncoder
from alpha_gfn.novelty import PoolSpan
from alpha_gfn.pairs import evaluate_subset
from mine_extensions import CONFIG, CONTINUATION, ROOT, build_policy, write_json


def load(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def record_selection(market, settings):
    results = ROOT / "results/extensions" / market
    runs = ROOT / "checkpoints/extensions" / market
    budget = settings["formula_budget"]
    rows = {}
    for method in settings["methods"]:
        evaluation = results / method / str(budget) / "validation"
        fingerprint = load(evaluation / "evaluation.json")["pool_sha256"]
        assert fingerprint == sha(runs / method / f"pool_{budget}.json")
        rows[method] = dict(rankic=load(evaluation / "metrics.json")["ric"], pool_sha256=fingerprint)
    selected = [m for m in rows if m != "B0" and rows[m]["rankic"] > rows["B0"]["rankic"]]
    decision = dict(market=market, attempts=budget, seed=settings["seed"],
                    selection_rule="Final validation RankIC strictly greater than B0",
                    config_sha256=sha(CONFIG), validation=rows, selected=selected)
    path = results / "selection.json"
    if path.exists():
        assert load(path) == decision
    else:
        assert not any((results / m / str(budget) / "test/metrics.json").exists() for m in rows)
        write_json(path, decision)
    return decision


def verify_math(settings):
    blocks = torch.tensor([0.10, -0.10, 0.10])
    assert temporal_quality(blocks, 0.5) == 0
    assert math.isclose(temporal_quality(torch.full((3,), -0.1), 0.5), 0.1, rel_tol=1e-6)
    early, late = training_blocks(412, settings["label_days"])
    assert early.stop - 1 + settings["label_days"] < late.start

    x = torch.tensor([[2.0, 1.0, 2.0, torch.nan, 1.0], [0.0, -torch.inf, 0.0, 1.0, torch.inf]])
    mask = x.isnan()
    equal = (x[:, None] == x[:, :, None]).float()
    original = ((equal / equal.sum(2, keepdim=True)) @ x.argsort().argsort().float().unsqueeze(-1)).squeeze(-1)
    original[mask] = 0
    torch.testing.assert_close(_rank_data(x, mask), original)

    basis = torch.eye(20).reshape(20, 1, 20)
    pool = SimpleNamespace(size=16, values=list(basis[:16]))
    novelty = PoolSpan(pool, settings["span_ridge"])
    mix = basis[:16].sum(0) / 4
    assert novelty.novelty(mix) < 1e-7
    assert novelty.novelty(basis[16]) > 0.999
    pool.values = [*pool.values[1:], basis[16]]
    assert novelty.novelty(basis[0]) > 0.999
    assert novelty.novelty(basis[16]) < 1e-7

    target = torch.tensor([1., -1., 1., -1.]).repeat(32)
    nuisance = torch.tensor([1., 1., -1., -1.]).repeat(32) * 8
    values = torch.stack((target + nuisance, target - nuisance), dim=1) / math.sqrt(65)
    stat = moments(values, target)
    penalty = settings["pair_ridge"]
    empty = torch.tensor([], dtype=torch.long)
    u0, uf, ug, ufg = [
        evaluate_subset(stat, stat, ids, penalty)[0].item()
        for ids in [empty, torch.tensor([0]), torch.tensor([1]), torch.arange(2)]
    ]
    assert ufg - u0 > 0.99 and ufg - uf - ug + u0 > 0.95


def verify_batch(settings):
    class FixedReward(GFNEnvCore):
        def reward(self, states):
            return torch.full((len(states.tensor),), REWARD_FLOOR, device=self.device)

    torch.manual_seed(0)
    np.random.seed(0)
    env = FixedReward(None, device=torch.device("cpu"), mask_dropout_prob=1.0)
    encoder = SequenceEncoder(len(FEATURES) + len(OPERATORS) + len(DELTA_TIMES) + len(CONSTANTS), "gnn")
    loss, _ = build_policy(encoder, env, settings)
    sampler = Sampler(loss.pf)
    traces = [sampler.sample_trajectories(env, n_trajectories=1, save_estimator_outputs=True)
              for _ in range(8)]
    expected = torch.stack([loss.loss(env, trace) for trace in traces]).mean()
    actual = batch_loss(env, loss, [pack(trace) for trace in traces])
    torch.testing.assert_close(actual, expected, atol=2e-4, rtol=1e-6)
    actual.backward()
    assert any(p.grad is not None and p.grad.abs().max() > 0 for p in loss.pf.parameters())


def verify_pairs(folder, settings, diagnostics=None):
    pool_groups = []
    pairs = load(folder / "pairs.json")
    assert len(pairs) == settings["formula_budget"] // 2
    for i, row in enumerate(pairs, 1):
        assert row["attempt"] == 2 * i
        if "interaction" not in row:
            assert not row["admitted"] and row["reward"] == settings["pair_reward_floor"]
            continue
        assert row["reference"] == pool_groups
        assert math.isclose(row["interaction"], row["joint"] - row["delta_f"] - row["delta_g"], abs_tol=1e-15)
        reward = settings["pair_reward_floor"] + max(0, row["joint"]) * max(0, row["interaction"])
        assert math.isclose(row["reward"], reward, rel_tol=1e-12)
        if row["admitted"]:
            assert row["joint"] > 0 and row["admitted_delta"] > 0
            if row["evicted_attempt"] is not None:
                pool_groups.remove(row["evicted_attempt"])
            pool_groups.append(row["attempt"])
            assert len(pool_groups) * 2 <= settings["pool_capacity"]

    if diagnostics is not None:
        assert len(diagnostics["pairs"]["persistence"]) == sum("ridge_weights" in row for row in pairs)
    for budget in settings["checkpoints"]:
        pool = load(folder / f"pool_{budget}.json")
        groups = pool["groups"]
        assert len(groups) * 2 == len(pool["exprs"])
        assert [num for group in groups for num in group["indices"]] == list(range(len(pool["exprs"])))
        for group in groups:
            row = pairs[group["attempt"] // 2 - 1]
            assert row["attempt"] <= budget and row["admitted"]
            assert [pool["exprs"][j] for j in group["indices"]] == [row["f"], row["g"]]
    assert [group["attempt"] for group in groups] == pool_groups


def verify_runs(market, settings):
    run = ROOT / "checkpoints/extensions" / market
    results = ROOT / "results/extensions" / market
    budget = settings["formula_budget"]
    selection = record_selection(market, settings)
    table = {}
    indices = {}
    for method in settings["methods"]:
        folder = run / method
        config = load(folder / "config.json")
        for k, expected in settings.items():
            if method != "M5" and k in {"pair_reward_floor", "pair_output_cache"}:
                continue
            assert config[k] == expected, (method, k, config[k], expected)
        assert config["method"] == method and config["market"] == market
        smoke = ROOT / "checkpoints/extensions-smoke" / market / method
        smoke_config = load(smoke / "config.json")
        smoke_final = load(smoke / f"mining_{smoke_config['formula_budget']}.json")
        assert smoke_final["updates"] > 0
        rows = load(folder / "candidates.json")
        assert len(rows) == budget
        duplicates = 0
        for i, row in enumerate(rows, 1):
            assert row["tokens"] <= 19
            assert np.isfinite(row["reward"]) and row["reward"] > 0
            if method == "M5" or not row["valid"]:
                continue
            decay = 1 - (i - 1) / budget
            aux = decay * (settings["ssl_weight"] * row["structure"] + settings["nov_weight"] * row["novelty"])
            assert math.isclose(row["auxiliary"], aux, abs_tol=1e-12)
            if row["duplicate"]:
                assert row["quality"] == 0 and row["novelty"] == 0 and not row["admitted"]
                duplicates += 1
            else:
                q = abs(row["ic"])
                if method == "M2":
                    q = max(0, abs(np.mean(row["block_ics"])) - settings["gamma"] * np.std(row["block_ics"]))
                assert math.isclose(row["quality"], q, abs_tol=1e-7)
                if method == "M4":
                    assert math.isclose(row["novelty"], row["span_novelty"])
            expected_reward = (REWARD_FLOOR + row["quality"] * (1 + aux) if method == "M1"
                               else max(REWARD_FLOOR, row["quality"] + aux))
            assert math.isclose(row["reward"], expected_reward, abs_tol=1e-12)

        for count in settings["checkpoints"]:
            mining = load(folder / f"mining_{count}.json")
            prefix = rows[:count]
            assert mining["attempts"] == count
            assert mining["updates"] == count // settings["update_freq"]
            expected_batch_size = settings["update_freq"] // (2 if method == "M5" else 1)
            assert all(row["batch_size"] == expected_batch_size and np.isfinite(row["loss"]) for row in mining["losses"])
            assert mining["evaluated"] == sum(row["evaluated"] for row in prefix)
            assert mining["valid"] == sum(row["valid"] for row in prefix)
            assert mining["unique"] == len({row["expr"] for row in prefix if row["valid"]})
            pool = folder / f"pool_{count}.json"
            assert len(load(pool)["exprs"]) == mining["pool_size"] <= settings["pool_capacity"]
            assert (folder / f"model_{count}.pt").stat().st_size > 0
            for split in ["validation", "test"] if count == budget else ["validation"]:
                folder_eval = results / method / str(count) / split
                assert sha(pool) == load(folder_eval / "evaluation.json")["pool_sha256"]
                assert np.isfinite(load(folder_eval / "metrics.json")["ric"])
                daily = pd.read_parquet(folder_eval / "daily.parquet")
                assert (daily.last_fit_label_date < daily.index).all()
                assert (daily.finite_targets == daily.finite_prediction_pairs).all()
                assert daily.index.equals(indices.setdefault(split, daily.index))

        first = torch.load(folder / f"model_{settings['checkpoints'][0]}.pt", weights_only=True, map_location="cpu")
        final = torch.load(folder / f"model_{budget}.pt", weights_only=True, map_location="cpu")
        assert any(not torch.equal(first[k], final[k]) for k in first if k.startswith("pf."))
        diagnostics = load(results / method / "diagnostics.json")
        if method == "M3":
            replay = mining["replay"]
            assert replay[0]["fresh"] == 64 and replay[0]["uniform"] == replay[0]["prioritized"] == 0
            assert all((row["fresh"], row["uniform"], row["prioritized"]) == (32, 16, 16) and
                       row["buffer_size"] <= 256 and row["refreshed_unique"] > 0 for row in replay[1:])
        elif method == "M4":
            example = diagnostics["span"]["in_span_example"]
            assert example["daily_max_abs_correlation"] < 0.30 and example["residual"] < 1e-6
        elif method == "M5":
            verify_pairs(folder, settings, diagnostics)
        else:
            assert duplicates > 0

        table[method] = dict(attempts=budget, valid=mining["valid"], evaluated=mining["evaluated"],
                             size=mining["pool_size"], updates=mining["updates"], zero_novelty_duplicates=duplicates)

    write_json(results / "audit.json", dict(methods=table, selection=selection["selected"],
                                             sessions={s: len(days) for s, days in indices.items()}))
    print(json.dumps(table, indent=2))


def verify_continuation(market, settings):
    settings = {**settings, **load(CONTINUATION)}
    source_budget, budget = settings["source_attempts"], settings["formula_budget"]
    original = ROOT / "checkpoints/extensions" / market
    runs = ROOT / "checkpoints/extensions-10000" / market
    original_val = ROOT / "results/extensions" / market / "B0" / str(source_budget) / "validation/daily.parquet"
    dates = pd.read_parquet(original_val).index
    results = ROOT / "results/extensions-10000" / market
    audit = {}
    for method in settings["methods"]:
        folder, source = runs / method, original / method
        config = load(folder / "config.json")
        for key in ("seed", "formula_budget", "checkpoints", "pool_capacity", "label_days", "schedule"):
            assert config[key] == settings[key]
        provenance = load(folder / "continuation.json")
        assert provenance["source"] == str((source / "resume.pt").relative_to(ROOT))
        assert provenance["source_attempts"] == source_budget
        assert provenance["source_checkpoint_sha256"] == sha(source / "resume.pt")
        assert provenance["source_policy_sha256"] == sha(source / f"model_{source_budget}.pt")
        assert provenance["source_pool_sha256"] == sha(source / f"pool_{source_budget}.json")
        decay = 1 - source_budget / budget
        assert provenance["first_ssl_weight"] == settings["ssl_weight"] * decay
        assert provenance["first_novelty_weight"] == settings["nov_weight"] * decay
        rows = load(folder / "candidates.json")
        assert len(rows) == budget and rows[:source_budget] == load(source / "candidates.json")
        assert all(row["tokens"] <= 19 and row["reward"] > 0 and np.isfinite(row["reward"]) for row in rows)
        for count in settings["checkpoints"]:
            mining = load(folder / f"mining_{count}.json")
            pool = folder / f"pool_{count}.json"
            assert mining["attempts"] == count and mining["updates"] == count // settings["update_freq"]
            assert [row["attempts"] for row in mining["losses"]] == list(range(64, count + 1, 64))
            assert mining["evaluated"] == sum(row["evaluated"] for row in rows[:count])
            assert mining["continuation_seconds"] > 0
            assert len(load(pool)["exprs"]) == mining["pool_size"] <= settings["pool_capacity"]
            assert (folder / f"model_{count}.pt").stat().st_size > 0
            evaluated = results / method / str(count) / "validation"
            assert load(evaluated / "evaluation.json")["pool_sha256"] == sha(pool)
            daily = pd.read_parquet(evaluated / "daily.parquet")
            assert dates.equals(daily.index) and (daily.last_fit_label_date < daily.index).all()
            assert (daily.finite_targets == daily.finite_prediction_pairs).all()
        latest = torch.load(folder / "resume.pt", weights_only=False, map_location="cpu")
        pending = budget % settings["update_freq"] // (2 if method == "M5" else 1)
        assert latest["attempts"] == budget and latest["origin"] == provenance and len(latest["pending"]) == pending
        assert latest["losses"][:source_budget // 64] == load(source / f"mining_{source_budget}.json")["losses"]
        if method == "M3":
            assert all((row["fresh"], row["uniform"], row["prioritized"]) == (32, 16, 16)
                       and row["buffer_size"] <= 256 for row in mining["replay"][1:])
        if method == "M5":
            assert load(folder / "pairs.json")[:source_budget // 2] == load(source / "pairs.json")
            verify_pairs(folder, settings)
        audit[method] = dict(source=provenance["source"], attempts=budget, updates=mining["updates"],
                             pool_size=mining["pool_size"], validation_rankic=load(evaluated / "metrics.json")["ric"])
        del latest
    write_json(results / "audit.json", audit)
    print(json.dumps(audit, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market")
    parser.add_argument("--record-selection", action="store_true")
    parser.add_argument("--continuation", action="store_true")
    args = parser.parse_args()
    settings = load(CONFIG)
    if args.record_selection:
        print(record_selection(args.market, settings))
    elif args.continuation:
        verify_continuation(args.market, settings)
    else:
        verify_math(settings)
        verify_batch(settings)
        verify_runs(args.market, settings)


if __name__ == "__main__":
    main()
