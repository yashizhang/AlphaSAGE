"""Conditional pair generation, frozen ridge rewards, and group admission."""

from collections import OrderedDict

import numpy as np
import torch
from torch import nn

from alphagen.utils.correlation import batch_pearsonr
from .config import MAX_EXPR_LENGTH
from .experiment import StudyEnv
from .interaction import moments, negative_mse, normalized, ridge_weights, subset, training_blocks


class PairEncoder(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, states):
        first, second = states.split(MAX_EXPR_LENGTH, dim=-1)
        context = self.encoder(first)
        after_separator = second[:, 0] >= 0
        if after_separator.any():
            combined = context.clone()
            combined[after_separator] = self.encoder(second[after_separator]) + 0.5 * context[after_separator]
            return combined
        return context


class RidgeBlock:
    def __init__(self, raw_target, days):
        self.days = days
        raw = raw_target[days]
        self.observed = raw.isfinite()
        self.target = normalized(raw)[self.observed]
        self.set_reference([])

    def columns(self, values):
        if not values:
            return self.target.new_empty((len(self.target), 0))
        return torch.stack([value[self.days][self.observed] for value in values], dim=1)

    def set_reference(self, values):
        self.panel = self.columns(values)
        self.stats = moments(self.panel, self.target)

    def augment(self, values):
        columns = self.columns(values)
        candidate_gram, candidate_cross, _ = moments(columns, self.target)
        gram, cross, energy = self.stats
        links = (self.panel.T @ columns / len(self.target)).double()
        return (
            torch.cat((torch.cat((gram, links), dim=1),
                       torch.cat((links.T, candidate_gram), dim=1)), dim=0),
            torch.cat((cross, candidate_cross)),
            energy,
        )


def evaluate_subset(fit, score, indices, penalty):
    fit_gram, fit_cross, _ = subset(fit, indices)
    weights = ridge_weights(fit_gram, fit_cross, penalty)
    return negative_mse(weights, *subset(score, indices)), weights


class PairStudy(StudyEnv):
    def __init__(self, pool, encoder, settings, method, device, target):
        super().__init__(pool, encoder, settings, method, device, pair=True)
        raw_target = target.evaluate(pool.data, pool.period)
        early, late = training_blocks(len(raw_target), settings["label_days"])
        self.fit = RidgeBlock(raw_target, early)
        self.score_block = RidgeBlock(raw_target, late)
        self.penalty = settings["pair_ridge"]
        self.floor = settings["pair_reward_floor"]
        self.cache = OrderedDict()
        self.pairs = []
        self.pair_history = []

    def evaluate_expression(self, expr):
        name = str(expr)
        if name not in self.cache:
            self.cache[name] = super().evaluate_expression(expr)
            if len(self.cache) > self.settings["pair_output_cache"]:
                self.cache.popitem(last=False)
        self.cache.move_to_end(name)
        return self.cache[name]

    def pool_metadata(self):
        return {"groups": [
            dict(indices=[i * 2, i * 2 + 1], screen_weights=pair["screen_weights"], attempt=pair["attempt"])
            for i, pair in enumerate(self.pairs)
        ]}

    def refresh_reference(self):
        values = self.pool.values[:self.pool.size]
        self.fit.set_reference(values)
        self.score_block.set_reference(values)

    def restore_pairs(self, pairs, history, cache):
        self.pairs, self.pair_history = pairs, history
        self.cache = OrderedDict([
            (name, None if candidate is None else type(candidate)(
                candidate.value.to(self.device), candidate.daily_ic.to(self.device), candidate.ic))
            for name, candidate in cache.items()
        ])
        self.refresh_reference()

    def admit_pair(self, exprs, candidates, correlations, pair_ic, group_to_remove, weights, row):
        pool = self.pool
        keep = list(range(pool.size))
        if group_to_remove is not None:
            self.pairs.pop(group_to_remove)
            del keep[2 * group_to_remove:2 * group_to_remove + 2]
            pool.size -= 2
            for name in ("exprs", "values", "embeddings"):
                items = getattr(pool, name)
                items[:pool.size] = [items[i] for i in keep]
                items[pool.size:] = [None] * (len(items) - pool.size)
            pool.single_ics[:pool.size] = pool.single_ics[keep]
            pool.mutual_ics[:pool.size, :pool.size] = pool.mutual_ics[np.ix_(keep, keep)]
        for j, (expr, candidate, mutual) in enumerate(zip(exprs, candidates, correlations)):
            links = np.abs(mutual[keep]).tolist()
            if j:
                links.append(abs(pair_ic))
            pool.mutual_ics[pool.size, pool.size] = 1
            pool._add_factor(expr, candidate.value, abs(candidate.ic), links)
        pool.weights[:pool.size] = weights.detach().cpu().numpy()
        self.pairs.append(dict(attempt=row["attempt"], screen_weights=row["screen_weights"]))
        self.refresh_reference()

    def score_pair(self, exprs, candidates, row):
        pool = self.pool
        n = pool.size
        reference = torch.arange(n, device=self.device)
        f_index, g_index = torch.arange(n, n + 2, device=self.device).split(1)
        values = [candidate.value for candidate in candidates]
        correlations = [pool.correlations(value) for value in values]
        pair_ic = batch_pearsonr(*values).mean().item()
        max_correlations = [float(abs(c).max(initial=0.0)) for c in correlations]
        baseline_reject = [
            c > pool.ic_mut_threshold or
            (n == pool.capacity and abs(candidate.ic) <= float(pool.single_ics[:n].min()))
            for c, candidate in zip(max_correlations, candidates)
        ]
        row.update(ic=[c.ic for c in candidates], pair_correlation=pair_ic, max_pool_correlation=max_correlations,
                   standalone_reject=baseline_reject,
                   baseline_pair_fails=any(baseline_reject) or abs(pair_ic) > pool.ic_mut_threshold)
        names = {str(expr) for expr in pool.exprs[:n]}
        first, second = map(str, exprs)
        if first == second or first in names or second in names:
            row["duplicate"] = True
            return self.floor

        fit = self.fit.augment(values)
        score = self.score_block.augment(values)
        subsets = [reference, torch.cat((reference, f_index)), torch.cat((reference, g_index)),
                   torch.arange(n + 2, device=self.device)]
        fits = [evaluate_subset(fit, score, indices, self.penalty) for indices in subsets]
        (u0, uf, ug, ufg) = torch.stack([utility for utility, _ in fits]).tolist()
        delta_f, delta_g, joint = uf - u0, ug - u0, ufg - u0
        interaction = joint - delta_f - delta_g
        row.update(u0=u0, delta_f=delta_f, delta_g=delta_g, joint=joint, interaction=interaction,
                   reference=[p["attempt"] for p in self.pairs])
        if joint > 0 and interaction > 0:
            row["ridge_weights"] = [weights.tolist() for _, weights in fits]

        if joint > 0:
            evict = None
            utility = ufg
            weights = fits[-1][1]
            if n == pool.capacity:
                slots = torch.arange(n, device=self.device) // 2
                all_groups = torch.arange(n // 2, device=self.device)
                retained = reference.expand(n // 2, n)[slots != all_groups[:, None]].view(n // 2, n - 2)
                candidate_indices = torch.cat((retained, subsets[-1][-2:].expand(n // 2, 2)), dim=1)
                alternatives, alternative_weights = evaluate_subset(fit, score, candidate_indices, self.penalty)
                evict = alternatives.argmax().item()
                utility, weights = alternatives[evict].item(), alternative_weights[evict]
            if utility > u0:
                signal_columns = subsets[-1][-2:]
                row["screen_weights"] = ridge_weights(*subset(fit, signal_columns)[:2], self.penalty).tolist()
                row["evicted_attempt"] = self.pairs[evict]["attempt"] if evict is not None else None
                self.admit_pair(exprs, candidates, correlations, pair_ic, evict, weights, row)
                row.update(admitted=True, admitted_delta=utility - u0)

        return self.floor + max(0.0, joint) * max(0.0, interaction)

    @torch.no_grad()
    def reward(self, final_states):
        rewards = []
        for state in final_states.tensor.tolist():
            segments = [state[:MAX_EXPR_LENGTH], state[MAX_EXPR_LENGTH:]]
            exprs, candidates, rows = zip(*(self.evaluate([i for i in segment if i >= 0])
                                             for segment in segments))
            row = dict(attempt=len(self.rows) + 2, f=rows[0]["expr"], g=rows[1]["expr"],
                       valid=all(c is not None for c in candidates), admitted=False)
            reward = self.score_pair(exprs, candidates, row) if row["valid"] else self.floor
            row["reward"] = reward
            self.pair_history.append(row)
            for data, candidate in zip(rows, candidates):
                data.update(pair=row["attempt"], reward=reward, admitted=row["admitted"])
                if candidate is not None:
                    data.update(ic=candidate.ic, block_ics=[b.mean().item() for b in
                                candidate.daily_ic.tensor_split(self.settings["num_temporal_blocks"])])
            self.rows.extend(rows)
            rewards.append(reward)
        return torch.tensor(rewards, device=self.device)


def make_pair_study(pool, backbone, settings, method, device, target):
    backbone = PairEncoder(backbone)
    return PairStudy(pool, backbone, settings, method, device, target), backbone
