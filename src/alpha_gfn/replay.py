"""Bounded off-policy trajectory replay for the AlphaSAGE study."""

from collections import deque
import math
import random

from .alpha_pool import Candidate
from .experiment import REWARD_FLOOR


class ReplayBuffer:
    def __init__(self, settings):
        self.entries = deque(maxlen=settings["replay_buffer_capacity"])
        self.replay_fraction = settings["replay_fraction"]
        self.priority_fraction = settings["prioritized_replay_fraction"]

    @staticmethod
    def attach(trace, result):
        expr, candidate = result
        trace["expr"] = expr
        trace["candidate"] = (Candidate(candidate.value.cpu(), candidate.daily_ic.cpu(), candidate.ic)
                              if candidate is not None else None)
        trace["priority"] = math.exp(trace["log_reward"])

    def batch(self, env, fresh):
        entries = list(self.entries)
        if not entries:
            batch = fresh
            uniform = prioritized = []
        else:
            replay_count = round(len(fresh) * self.replay_fraction)
            priority_count = round(replay_count * self.priority_fraction)
            uniform_count = replay_count - priority_count
            uniform = (random.sample(entries, uniform_count) if len(entries) >= uniform_count
                       else random.choices(entries, k=uniform_count))
            prioritized = random.choices(entries, weights=[t["priority"] for t in entries], k=priority_count)
            batch = random.sample(fresh, len(fresh) - replay_count)

        refreshed = {}
        for trace in uniform + prioritized:
            key = id(trace)
            if key not in refreshed:
                candidate = trace["candidate"]
                reward = REWARD_FLOOR
                if candidate is not None:
                    candidate = Candidate(candidate.value.to(env.device), candidate.daily_ic.to(env.device), candidate.ic)
                    state = trace["states"][-2, 0].to(env.device)
                    reward, _ = env.score(trace["expr"], candidate, state, insert=False)
                trace["priority"] = reward
                refreshed[key] = math.log(reward)
            batch.append({**trace, "log_reward": refreshed[key]})

        self.entries.extend(trace for trace in fresh if trace["expr"] is not None)
        names = {str(trace["expr"]) for trace in self.entries}
        return batch, dict(fresh=len(fresh) - len(uniform) - len(prioritized), uniform=len(uniform),
                           prioritized=len(prioritized), buffer_size=len(self.entries),
                           buffer_unique=len(names), refreshed_unique=len(refreshed))
