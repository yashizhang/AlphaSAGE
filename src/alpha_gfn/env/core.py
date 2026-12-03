import random
from typing import List, Tuple, Optional
import torch
import numpy as np
import math
from torch import nn
from gfn.env import DiscreteEnv
from gfn.states import DiscreteStates
from gfn.actions import Actions

from alphagen.data.tokens import *
from alphagen.data.tree import ExpressionBuilder, OutOfDataRangeError
from ..config import *
from ..alpha_pool import AlphaPoolGFN
from ..preprocessors import IntegerPreprocessor

class GFNEnvCore(DiscreteEnv):
    def __init__(self, pool: AlphaPoolGFN, 
                 encoder: nn.Module = None, 
                 device: torch.device = torch.device('cuda:0'), 
                 mask_dropout_prob: float = 0.1,
                 ssl_weight: float = 0.1,
                 nov_weight: float = 0.1,
                 pair: bool = False):
        self.pool = pool
        self.encoder = encoder
        self.mask_dropout_prob = mask_dropout_prob
        self.ssl_weight = ssl_weight
        self.nov_weight = nov_weight
        self.pair = pair
        
        self.beg_token = [BEG_TOKEN]
        self.operators = [OperatorToken(op) for op in OPERATORS]
        self.features = [FeatureToken(feat) for feat in FEATURES]
        self.delta_times = [DeltaTimeToken(dt) for dt in DELTA_TIMES]
        self.constants = [ConstantToken(c) for c in CONSTANTS]
        self.sep_token = [SEP_TOKEN]
        self.action_list: List[Token] = self.beg_token + self.operators + self.features + self.delta_times + self.constants + self.sep_token
        self.id_to_token_map = {i: token for i, token in enumerate(self.action_list)}
        self.separator_action = len(self.action_list) - 1
        width = MAX_EXPR_LENGTH * (2 if pair else 1)
        end_action = self.separator_action + int(pair)
        s0 = torch.full((width,), -1, dtype=torch.long, device=device)
        s0[0] = self.token_to_id_map[BEG_TOKEN]
        sf = torch.full_like(s0, end_action)

        super().__init__(
            n_actions=end_action + 1,
            s0=s0,
            sf=sf,
            state_shape=(width,),
            dummy_action=torch.tensor([-1], dtype=torch.long, device=device),
            exit_action=torch.tensor([end_action], dtype=torch.long, device=device),
            device_str=str(device),
            preprocessor=IntegerPreprocessor(output_dim=width),
        )

    @property
    def token_to_id_map(self):
        # The last action is the exit action
        mapping = {token: i for i, token in enumerate(self.action_list)}
        return mapping

    def set_encoder(self, encoder: nn.Module):
        self.encoder = encoder

    def tensor_to_tokens(self, tensor: torch.Tensor) -> List[Optional[Token]]:
        return [self.id_to_token_map.get(i.item()) for i in tensor]
        
    def step(self, states: DiscreteStates, actions: Actions) -> torch.Tensor:
        result = states.tensor.clone()
        for i, (state, action) in enumerate(zip(states.tensor.tolist(), actions.tensor[:, 0].tolist())):
            if action == self.separator_action + int(self.pair):
                result[i] = self.sf
            elif self.pair and action == self.separator_action:
                result[i, MAX_EXPR_LENGTH] = self.token_to_id_map[BEG_TOKEN]
            else:
                offset = MAX_EXPR_LENGTH if self.pair and state[MAX_EXPR_LENGTH] >= 0 else 0
                segment = state[offset:offset + MAX_EXPR_LENGTH]
                if -1 in segment:
                    result[i, offset + segment.index(-1)] = action
        return result

    def backward_step(self, states: DiscreteStates, actions: Actions) -> torch.Tensor:
        raise NotImplementedError

    def expression_mask(self, token_ids):
        builder = ExpressionBuilder()
        for token_id in token_ids[1:]:
            builder.add_token(self.id_to_token_map[token_id])
        full = len(token_ids) >= MAX_EXPR_LENGTH
        finish = full or builder.is_valid()
        valid = [False] + [builder.validate(token) for token in self.action_list[1:-1]]
        dropout = self.mask_dropout_prob * len(token_ids) / MAX_EXPR_LENGTH
        if finish and (np.random.rand() < dropout or (self.pair and full)):
            valid = [False] * len(valid)
        return valid, finish

    def update_masks(self, states: DiscreteStates):
        batch_masks = []
        for state in states.tensor.tolist():
            if state[0] != self.token_to_id_map[BEG_TOKEN]:
                batch_masks.append([False] * self.n_actions)
                continue
            second = self.pair and state[MAX_EXPR_LENGTH] >= 0
            offset = MAX_EXPR_LENGTH if second else 0
            actions, finish = self.expression_mask([i for i in state[offset:offset + MAX_EXPR_LENGTH] if i >= 0])
            if self.pair:
                batch_masks.append(actions + [finish and not second, finish and second])
            else:
                batch_masks.append(actions + [finish])
        states.forward_masks = torch.tensor(batch_masks, dtype=torch.bool, device=self.device)

    def reward(self, final_states: DiscreteStates) -> torch.Tensor:
        rewards = []
        for state_tensor in final_states.tensor:
            builder = ExpressionBuilder()
            token_ids = [tid.item() for tid in state_tensor if tid >= 0]
            
            # Reconstruct the expression for reward calculation
            for token_id in token_ids[1:]:
                builder.add_token(self.id_to_token_map[token_id])

            reward = 0.0
            if builder.is_valid():
                try:
                    expr = builder.get_tree()
                    
                    # Compute embedding only for this valid expression
                    embedding = None
                    if self.encoder is not None:
                        with torch.no_grad():
                            # Add batch dimension for single state
                            single_state = state_tensor.unsqueeze(0)
                            embedding = self.encoder(single_state).squeeze(0)
                    ic_reward, nov_reward, ssl_reward = self.pool.try_new_expr_with_ssl(expr, embedding)
                    reward = ic_reward + self.ssl_weight * ssl_reward + self.nov_weight * nov_reward
                except OutOfDataRangeError:
                    reward = 0.0
            rewards.append(np.maximum(reward, np.exp(-10)))
        
        return torch.tensor(rewards, dtype=torch.float, device=self.device)

