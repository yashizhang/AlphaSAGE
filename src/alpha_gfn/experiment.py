"""Mining rewards and trajectory batches for the matched AlphaSAGE study."""

import math

import torch
from gfn.containers import Trajectories

from alphagen.data.tree import ExpressionBuilder, OutOfDataRangeError
from .env.core import GFNEnvCore


REWARD_FLOOR = math.exp(-10)


def temporal_quality(block_ics, gamma):
    return (block_ics.mean().abs() - gamma * block_ics.std(unbiased=False)).clamp_min(0).item()


class StudyEnv(GFNEnvCore):
    def __init__(self, pool, backbone, settings, method, device, pair=False):
        super().__init__(pool=pool, encoder=backbone, device=device,
                         mask_dropout_prob=settings["mask_dropout_prob"], pair=pair)
        self.method = method
        self.settings = settings
        self.rows = []
        self.last_candidate = None
        self.span = None
        if method == "M4":
            from .novelty import PoolSpan
            self.span = PoolSpan(pool, settings["span_ridge"])

    def expression(self, tokens):
        builder = ExpressionBuilder()
        for action in tokens[1:]:
            builder.add_token(self.id_to_token_map[action])
        return builder.get_tree() if builder.is_valid() else None

    def evaluate(self, tokens):
        expr = self.expression(tokens)
        row = dict(expr=str(expr) if expr is not None else None, tokens=len(tokens) - 1,
                   evaluated=False, valid=False, admitted=False)
        candidate = None
        if expr is not None:
            before = self.pool.eval_cnt
            candidate = self.evaluate_expression(expr)
            row["evaluated"] = self.pool.eval_cnt > before
        row["valid"] = candidate is not None
        return expr, candidate, row

    def evaluate_expression(self, expr):
        try:
            return self.pool.evaluate_candidate(expr)
        except OutOfDataRangeError:
            return None

    @torch.no_grad()
    def score(self, expr, candidate, state, insert):
        pool = self.pool
        mutual = pool.correlations(candidate.value)
        max_correlation = abs(mutual).max(initial=0.0)
        duplicate = pool.duplicate(expr, max_correlation)
        blocks = torch.stack([part.mean() for part in
                              candidate.daily_ic.tensor_split(self.settings["num_temporal_blocks"])])
        quality = abs(candidate.ic)
        if self.method == "M2":
            quality = temporal_quality(blocks, self.settings["gamma"])
        span = self.span.novelty(candidate.value) if self.span is not None else None
        novelty = max(0.0, 1 - max_correlation) if span is None else span
        if duplicate:
            quality = novelty = 0.0

        embedding = self.encoder(state.unsqueeze(0)).squeeze(0)
        admitted = insert and not duplicate and pool.admit(expr, candidate, mutual, embedding)
        structure = pool.compute_ssl_reward(expr, embedding, candidate.value)
        auxiliary = self.ssl_weight * structure + self.nov_weight * novelty
        reward = (REWARD_FLOOR + quality * (1 + auxiliary)
                  if self.method == "M1" else max(REWARD_FLOOR, quality + auxiliary))
        return reward, dict(ic=candidate.ic, block_ics=blocks.tolist(), quality=quality,
                            max_correlation=float(max_correlation), duplicate=duplicate,
                            novelty=float(novelty), span_novelty=span, structure=float(structure),
                            auxiliary=float(auxiliary), admitted=bool(admitted))

    @torch.no_grad()
    def reward(self, final_states):
        rewards = []
        for state in final_states.tensor:
            tokens = [i for i in state.tolist() if i >= 0]
            expr, candidate, row = self.evaluate(tokens)
            value = REWARD_FLOOR
            if candidate is not None:
                value, extra = self.score(expr, candidate, state, insert=True)
                row.update(extra)
            row["reward"] = float(value)
            self.rows.append(row)
            if self.method == "M3":
                self.last_candidate = (expr, candidate)
            rewards.append(value)
        return torch.tensor(rewards, dtype=torch.float32, device=self.device)


def pack(trajectory):
    states = trajectory.states
    return dict(states=states.tensor.cpu(), forward=states.forward_masks.cpu(),
                backward=states.backward_masks.cpu(), actions=trajectory.actions.tensor.cpu(),
                log_reward=trajectory.log_rewards.item())


def batch_loss(env, loss_fn, traces):
    """Rebuild a training batch without re-sampling its saved grammar masks."""
    lengths = [t["actions"].shape[0] for t in traces]
    max_steps, n = max(lengths), len(lengths)
    states = env.sf.cpu().expand(max_steps + 1, n, *env.state_shape).clone()
    forward = torch.zeros((max_steps + 1, n, env.n_actions), dtype=torch.bool)
    backward = torch.ones((max_steps + 1, n, env.n_actions - 1), dtype=torch.bool)
    actions = torch.full((max_steps, n, 1), -1, dtype=torch.long)
    for i, (trace, k) in enumerate(zip(traces, lengths)):
        states[:k + 1, i:i + 1] = trace["states"]
        forward[:k + 1, i:i + 1] = trace["forward"]
        backward[:k + 1, i:i + 1] = trace["backward"]
        actions[:k, i:i + 1] = trace["actions"]
    states = env.States(states.to(env.device), forward.to(env.device), backward.to(env.device))
    actions = env.actions_from_tensor(actions.to(env.device))
    valid = ~actions.is_dummy
    source = states[:-1][valid]
    logits = loss_fn.pf(source).masked_fill(~source.forward_masks, -torch.inf)
    # The entropy term masks padded steps after calculating softmax.
    outputs = logits.new_zeros((max_steps, n, env.n_actions))
    outputs[valid] = logits
    trajectories = Trajectories(
        env=env, states=states, actions=actions,
        when_is_done=torch.tensor(lengths, device=env.device),
        log_rewards=torch.tensor([t["log_reward"] for t in traces], device=env.device),
        estimator_outputs=outputs,
    )
    return loss_fn.loss(env, trajectories)
