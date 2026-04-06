import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.nn import CrossEntropyLoss, MSELoss
from torch.distributions import Normal, Independent
from torch.distributions.transformed_distribution import TransformedDistribution
from torch.distributions.transforms import TanhTransform
import transformers
from transformers.activations import ACT2FN
from transformers.modeling_utils import (
    Conv1D,
    PreTrainedModel,
)
from transformers.utils import logging
from transformers.models.gpt2.configuration_gpt2 import GPT2Config
import torch.nn.functional as F




logger = logging.get_logger(__name__)

class Pooling(nn.Module):
    def __init__(self, window_size):
        super(Pooling, self).__init__()
        self.W = window_size
        self.pooling = nn.AvgPool1d(kernel_size=window_size, stride=1, padding=0)
        print("Pooling window size: ", window_size)

    def forward(self, x): # Shape: (B, L, D)
        x = F.pad(x, (0, 0, self.W-1, 0), mode='constant', value=0)  # Shape: (B, L + W - 1, D)
        x_transposed = x.transpose(1, 2)  # Shape: (B, D, L + W - 1)
        pooled = self.pooling(x_transposed).transpose(1, 2)  # Shape: (B, L, D)
        # edge case
        x_sum = torch.cumsum(x, dim=1)[:, self.W-1:2*self.W-2]
        weights = torch.arange(1, self.W).to(x.device).unsqueeze(0).unsqueeze(-1)
        x_avg = x_sum / weights
        pooled[:, :self.W-1, :] = x_avg
        return pooled

class AveragePooling2(nn.Module):
    def __init__(self):
        super(AveragePooling2, self).__init__()
        self.window_size = 2
    def forward(self, x):
        W = self.window_size
        B, L, D = x.shape
        # 使用F.pad进行填充
        pad_size = W - 1
        x_padded = F.pad(x, (0, 0, pad_size, 0), mode='constant', value=0)  # (B, L + W -1, D)
        # 计算滑动窗口的和
        sum_windows = x_padded[:, :-W+1, :] + x_padded[:, 1:, :]
        avg_windows = sum_windows / W
        # 处理边界
        y = torch.zeros_like(x)
        y[:, 0, :] = x[:, 0, :]
        y[:, 1:, :] = avg_windows[:, :L-1, :]
        return y

class AveragePooling3(nn.Module):
    def __init__(self):
        super(AveragePooling3, self).__init__()
        self.window_size = 3

    def forward(self, x):
        W = self.window_size
        B, L, D = x.shape

        # 使用F.pad进行填充
        pad_size = W - 1
        x_padded = F.pad(x, (0, 0, pad_size, 0), mode='constant', value=0)  # (B, L + W -1, D)
        # print(x_padded.shape)

        # 计算滑动窗口的和
        sum_windows = x_padded[:, :-W+1, :] + x_padded[:, 1:-W+2, :] + x_padded[:, 2:, :]
        avg_windows = sum_windows / W

        # 处理边界
        y = torch.zeros_like(x)
        y[:, 0, :] = x[:, 0, :]
        y[:, 1, :] = (x[:, 0, :] + x[:, 1, :]) / 2
        y[:, 2:, :] = avg_windows[:, :L-2, :]

        return y



class AveragePooling4(nn.Module):
    def __init__(self):
        super(AveragePooling4, self).__init__()
        self.window_size = 4

    def forward(self, x):
        W = self.window_size
        B, L, D = x.shape

        # 使用F.pad进行填充
        pad_size = W - 1
        x_padded = F.pad(x, (0, 0, pad_size, 0), mode='constant', value=0)  # (B, L + W -1, D)
        # print(x_padded.shape)

        # 计算滑动窗口的和
        # sum_windows = x_padded[:, :-W+1, :] + x_padded[:, 1:-W+2, :] + x_padded[:, 2:, :]
        sum_windows = x_padded[:, :-W+1, :] + x_padded[:, 1:-W+2, :] + x_padded[:, 2:-W+3, :] + x_padded[:, 3:, :]
        avg_windows = sum_windows / 4

        # 处理边界
        y = torch.zeros_like(x)
        y[:, 0, :] = x[:, 0, :]
        y[:, 1, :] = (x[:, 0, :] + x[:, 1, :]) / 2
        y[:, 2, :] = (x[:, 0, :] + x[:, 1, :] + x[:, 2, :]) / 3
        y[:, 3:, :] = avg_windows[:, :L-3, :]

        return y

class AveragePooling6(nn.Module):
    def __init__(self):
        super(AveragePooling6, self).__init__()
        self.window_size = 6

    def forward(self, x):
        W = self.window_size
        B, L, D = x.shape

        # 使用F.pad进行填充
        pad_size = W - 1
        x_padded = F.pad(x, (0, 0, pad_size, 0), mode='constant', value=0)  # (B, L + W -1, D)
        # print(x_padded.shape)

        # 计算滑动窗口的和
        # sum_windows = x_padded[:, :-W+1, :] + x_padded[:, 1:-W+2, :] + x_padded[:, 2:, :]
        # sum_windows = x_padded[:, :-W+1, :] + x_padded[:, 1:-W+2, :] + x_padded[:, 2:-W+3, :] + x_padded[:, 3:, :]
        sum_windows = x_padded[:, :-W+1, :] + x_padded[:, 1:-W+2, :] + x_padded[:, 2:-W+3, :] + x_padded[:, 3:-W+4, :] + x_padded[:, 4:-W+5, :] + x_padded[:, 5:, :]
        avg_windows = sum_windows / W

        # 处理边界
        y = torch.zeros_like(x)
        y[:, 0, :] = x[:, 0, :]
        y[:, 1, :] = (x[:, 0, :] + x[:, 1, :]) / 2
        y[:, 2, :] = (x[:, 0, :] + x[:, 1, :] + x[:, 2, :]) / 3
        y[:, 3, :] = (x[:, 0, :] + x[:, 1, :] + x[:, 2, :] + x[:, 3, :]) / 4
        y[:, 4, :] = (x[:, 0, :] + x[:, 1, :] + x[:, 2, :] + x[:, 3, :] + x[:, 4, :]) / 5
        y[:, 5:, :] = avg_windows[:, :L-5, :]
        return y



class AveragePooling9(nn.Module):
    def __init__(self):
        super(AveragePooling9, self).__init__()
        self.window_size = 9

    def forward(self, x):
        W = self.window_size
        B, L, D = x.shape

        # 使用F.pad进行填充
        pad_size = W - 1
        x_padded = F.pad(x, (0, 0, pad_size, 0), mode='constant', value=0)  # (B, L + W -1, D)
        # print(x_padded.shape)

        # 计算滑动窗口的和
        # sum_windows = x_padded[:, :-W+1, :] + x_padded[:, 1:-W+2, :] + x_padded[:, 2:, :]
        # sum_windows = x_padded[:, :-W+1, :] + x_padded[:, 1:-W+2, :] + x_padded[:, 2:-W+3, :] + x_padded[:, 3:, :]
        # sum_windows = x_padded[:, :-W+1, :] + x_padded[:, 1:-W+2, :] + x_padded[:, 2:-W+3, :] + x_padded[:, 3:-W+4, :] + x_padded[:, 4:-W+5, :] + x_padded[:, 5:, :]
        sum_windows = x_padded[:, :-W+1, :] + x_padded[:, 1:-W+2, :] + x_padded[:, 2:-W+3, :] + x_padded[:, 3:-W+4, :] + x_padded[:, 4:-W+5, :] + x_padded[:, 5:-W+6, :] + x_padded[:, 6:-W+7, :] + x_padded[:, 7:-W+8, :] + x_padded[:, 8:, :]
        avg_windows = sum_windows / W

        # 处理边界
        y = torch.zeros_like(x)
        y[:, 0, :] = x[:, 0, :]
        y[:, 1, :] = (x[:, 0, :] + x[:, 1, :]) / 2
        y[:, 2, :] = (x[:, 0, :] + x[:, 1, :] + x[:, 2, :]) / 3
        y[:, 3, :] = (x[:, 0, :] + x[:, 1, :] + x[:, 2, :] + x[:, 3, :]) / 4
        y[:, 4, :] = (x[:, 0, :] + x[:, 1, :] + x[:, 2, :] + x[:, 3, :] + x[:, 4, :]) / 5
        y[:, 5, :] = (x[:, 0, :] + x[:, 1, :] + x[:, 2, :] + x[:, 3, :] + x[:, 4, :] + x[:, 5, :]) / 6
        y[:, 6, :] = (x[:, 0, :] + x[:, 1, :] + x[:, 2, :] + x[:, 3, :] + x[:, 4, :] + x[:, 5, :] + x[:, 6, :]) / 7
        y[:, 7, :] = (x[:, 0, :] + x[:, 1, :] + x[:, 2, :] + x[:, 3, :] + x[:, 4, :] + x[:, 5, :] + x[:, 6, :] + x[:, 7, :]) / 8
        y[:, 8:, :] = avg_windows[:, :L-8, :]

        return y


class AveragePooling12(nn.Module):
    def __init__(self):
        super(AveragePooling12, self).__init__()
        self.window_size = 12

    def forward(self, x):
        W = self.window_size
        B, L, D = x.shape

        # 使用F.pad进行填充
        pad_size = W - 1
        x_padded = F.pad(x, (0, 0, pad_size, 0), mode='constant', value=0)  # (B, L + W -1, D)
        # print(x_padded.shape)

        # 计算滑动窗口的和
        # sum_windows = x_padded[:, :-W+1, :] + x_padded[:, 1:-W+2, :] + x_padded[:, 2:, :]
        # sum_windows = x_padded[:, :-W+1, :] + x_padded[:, 1:-W+2, :] + x_padded[:, 2:-W+3, :] + x_padded[:, 3:, :]
        # sum_windows = x_padded[:, :-W+1, :] + x_padded[:, 1:-W+2, :] + x_padded[:, 2:-W+3, :] + x_padded[:, 3:-W+4, :] + x_padded[:, 4:-W+5, :] + x_padded[:, 5:, :]
        # sum_windows = x_padded[:, :-W+1, :] + x_padded[:, 1:-W+2, :] + x_padded[:, 2:-W+3, :] + x_padded[:, 3:-W+4, :] + x_padded[:, 4:-W+5, :] + x_padded[:, 5:-W+6, :] + x_padded[:, 6:-W+7, :] + x_padded[:, 7:-W+8, :] + x_padded[:, 8:, :]
        sum_windows = x_padded[:, :-W+1, :] + x_padded[:, 1:-W+2, :] + x_padded[:, 2:-W+3, :] + x_padded[:, 3:-W+4, :] + x_padded[:, 4:-W+5, :] + x_padded[:, 5:-W+6, :] + x_padded[:, 6:-W+7, :] + x_padded[:, 7:-W+8, :] + x_padded[:, 8:-W+9, :] + x_padded[:, 9:-W+10, :] + x_padded[:, 10:-W+11, :] + x_padded[:, 11:, :]
        avg_windows = sum_windows / W

        # 处理边界
        y = torch.zeros_like(x)
        y[:, 0, :] = x[:, 0, :]
        y[:, 1, :] = (x[:, 0, :] + x[:, 1, :]) / 2
        y[:, 2, :] = (x[:, 0, :] + x[:, 1, :] + x[:, 2, :]) / 3
        y[:, 3, :] = (x[:, 0, :] + x[:, 1, :] + x[:, 2, :] + x[:, 3, :]) / 4
        y[:, 4, :] = (x[:, 0, :] + x[:, 1, :] + x[:, 2, :] + x[:, 3, :] + x[:, 4, :]) / 5
        y[:, 5, :] = (x[:, 0, :] + x[:, 1, :] + x[:, 2, :] + x[:, 3, :] + x[:, 4, :] + x[:, 5, :]) / 6
        y[:, 6, :] = (x[:, 0, :] + x[:, 1, :] + x[:, 2, :] + x[:, 3, :] + x[:, 4, :] + x[:, 5, :] + x[:, 6, :]) / 7
        y[:, 7, :] = (x[:, 0, :] + x[:, 1, :] + x[:, 2, :] + x[:, 3, :] + x[:, 4, :] + x[:, 5, :] + x[:, 6, :] + x[:, 7, :]) / 8
        y[:, 8, :] = (x[:, 0, :] + x[:, 1, :] + x[:, 2, :] + x[:, 3, :] + x[:, 4, :] + x[:, 5, :] + x[:, 6, :] + x[:, 7, :] + x[:, 8, :]) / 9
        y[:, 9, :] = (x[:, 0, :] + x[:, 1, :] + x[:, 2, :] + x[:, 3, :] + x[:, 4, :] + x[:, 5, :] + x[:, 6, :] + x[:, 7, :] + x[:, 8, :] + x[:, 9, :]) / 10
        y[:, 10, :] = (x[:, 0, :] + x[:, 1, :] + x[:, 2, :] + x[:, 3, :] + x[:, 4, :] + x[:, 5, :] + x[:, 6, :] + x[:, 7, :] + x[:, 8, :] + x[:, 9, :] + x[:, 10, :]) / 11
        y[:, 11:, :] = avg_windows[:, :L-11, :]

        return y

class AveragePoolingFull(nn.Module):
    def __init__(self):
        super(AveragePoolingFull, self).__init__()

    def forward(self, x):
        # 计算累积和
        B, L, D = x.shape
        x = torch.cumsum(x, dim=1)
        # 除以{idx+1}表示平均池化"
        x = x / (torch.arange(x.shape[1]) + 1).unsqueeze(0).unsqueeze(-1).to(x.device)
        assert x.shape == (B, L, D)
        return x





class Block(nn.Module):
    def __init__(self, config, index, scale=False):
        super().__init__()
        hidden_size = config.n_embd
        inner_dim = config.n_inner if config.n_inner is not None else 4 * hidden_size

        self.ln_1 = nn.LayerNorm(hidden_size, eps=config.layer_norm_epsilon)
        self.pool = Pooling(config.pool_size)
        self.ln_2 = nn.LayerNorm(hidden_size, eps=config.layer_norm_epsilon)
        
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, 4*hidden_size),
            nn.GELU(),
            nn.Linear(4*hidden_size, hidden_size),
            nn.Dropout(config.drop_p),
        )
            
        self.index = index

    def forward(
            self,
            hidden_states,
    ):
        conv_output = self.pool(self.ln_1(hidden_states))
        hidden_states = conv_output + hidden_states
        # 严格意义上来说，上面应该使用的是hidden_states = conv_output, 不应该加上残差
        feed_forward_hidden_states = self.mlp(self.ln_2(hidden_states))
        
        hidden_states = hidden_states + feed_forward_hidden_states
        
        return hidden_states


class GPT2PreTrainedModel(PreTrainedModel):
    """
    An abstract class to handle weights initialization and a simple interface for downloading and loading pretrained
    models.
    """

    config_class = GPT2Config
    base_model_prefix = "transformer"

    def __init__(self, *inputs, **kwargs):
        super().__init__(*inputs, **kwargs)

    def _init_weights(self, module):
        """Initialize the weights."""
        if isinstance(module, (nn.Linear, nn.Embedding)):
            # Slightly different from the TF version which uses truncated_normal for initialization
            # cf https://github.com/pytorch/pytorch/pull/5617
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if isinstance(module, (nn.Linear)) and module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
            # module.weight.data.fill_(.01)  # KL: Adapter change


class GPT2Model(GPT2PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)

        self.drop = nn.Dropout(config.embd_pdrop)
        self.h = nn.ModuleList([Block(config, index, scale=True) for index in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)

        self.init_weights()

    def forward(self, inputs_embeds=None, output_hidden_states=False):
        input_shape = inputs_embeds.size()[:-1]
        batch_size = inputs_embeds.shape[0]
        if output_hidden_states:
            states = []


        device = inputs_embeds.device

        hidden_states = inputs_embeds 
        hidden_states = self.drop(hidden_states)

        output_shape = input_shape + (hidden_states.size(-1),)

        for i, block in enumerate(self.h):
            hidden_states = block(hidden_states)
            if output_hidden_states:
                states.append(hidden_states)

        hidden_states = self.ln_f(hidden_states)

        if output_hidden_states:
            return hidden_states, states

        return hidden_states
    


class DecisionPoolFormer(nn.Module):

    """
    This model uses GPT to model (Return_1, state_1, action_1, Return_2, state_2, ...)
    """

    def __init__(
            self,
            state_dim,
            act_dim,
            hidden_size,
            max_length=None,
            max_ep_len=4096,
            action_tanh=True,
            remove_act_embs=False,
            **kwargs
    ):
        super().__init__()
        print("Using DecisionPoolFormer")
        
        self.state_dim = state_dim
        self.act_dim = act_dim
        self.max_length = max_length
        self.hidden_size = hidden_size
        pool_size = kwargs.get("pool_size", 6)
        print("Using pool size: ", pool_size)
        
        config = transformers.GPT2Config(
            vocab_size=1,  # doesn't matter -- we don't use the vocab
            n_embd=hidden_size,
            remove_act_embs=remove_act_embs,
            n_positions=max_length,
            **kwargs
        )
        self.env_name = config.env_name

        # note: the only difference between this GPT2Model and the default Huggingface version
        # is that the positional embeddings are removed (since we'll add those ourselves)
        self.transformer = GPT2Model(config)
        
        self.remove_act_embs = remove_act_embs

        self.embed_timestep = nn.Embedding(max_ep_len, hidden_size)
        self.embed_return = torch.nn.Linear(1, hidden_size)
        self.embed_state = torch.nn.Linear(self.state_dim, hidden_size)
        self.embed_action = torch.nn.Linear(self.act_dim, hidden_size)

        self.embed_ln = nn.LayerNorm(hidden_size)

        self.predict_action = nn.Sequential(
            *([nn.Linear(hidden_size, self.act_dim)] + ([nn.Tanh()] if action_tanh else []))
        )
        
    def forward(self, states, actions, returns_to_go, timesteps):
        batch_size, seq_length = states.shape[0], states.shape[1]
            
        time_embeddings = self.embed_timestep(timesteps)
        state_embeddings = self.embed_state(states) + time_embeddings
        returns_embeddings = self.embed_return(returns_to_go) + time_embeddings
        if not self.remove_act_embs:
            action_embeddings = self.embed_action(actions) + time_embeddings

        # this makes the sequence look like (R_1, s_1, a_1, R_2, s_2, a_2, ...)
        # which works nice in an autoregressive sense since states predict actions
        if self.remove_act_embs:
            num_token_type = 2
            stacked_inputs = torch.stack(
                (returns_embeddings, state_embeddings), dim=1
            ).permute(0, 2, 1, 3).reshape(batch_size, num_token_type*seq_length, self.hidden_size)
        else:
            num_token_type = 3
            stacked_inputs = torch.stack(
                (returns_embeddings, state_embeddings, action_embeddings), dim=1
            ).permute(0, 2, 1, 3).reshape(batch_size, num_token_type*seq_length, self.hidden_size)
        stacked_inputs = self.embed_ln(stacked_inputs)

        # we feed in the input embeddings (not word indices as in NLP) to the model
        x = self.transformer(inputs_embeds=stacked_inputs)

        # reshape x so that the second dimension corresponds to the original
        # returns (0), states (1), or actions (2); i.e. x[:,1,t] is the token for s_t
        x = x.reshape(batch_size, seq_length, num_token_type, self.hidden_size).permute(0, 2, 1, 3)

        state_reps = x[:,1]
        
        action_preds = self.predict_action(state_reps)  # predict next action given state

        return action_preds

    def get_action(self, states, actions, returns_to_go, timesteps):
        # we don't care about the past rewards in this model

        states = states.reshape(1, -1, self.state_dim)
        actions = actions.reshape(1, -1, self.act_dim)
        returns_to_go = returns_to_go.reshape(1, -1, 1)
        timesteps = timesteps.reshape(1, -1)

        states = states[:,-self.max_length:]
        actions = actions[:,-self.max_length:]
        returns_to_go = returns_to_go[:,-self.max_length:]
        timesteps = timesteps[:,-self.max_length:]

        states = torch.cat(
            [torch.zeros((states.shape[0], self.max_length-states.shape[1], self.state_dim), device=states.device), states],
            dim=1).to(dtype=torch.float32)
        actions = torch.cat(
            [torch.zeros((actions.shape[0], self.max_length - actions.shape[1], self.act_dim), device=actions.device), actions],
            dim=1).to(dtype=torch.float32)
        returns_to_go = torch.cat(
            [torch.zeros((returns_to_go.shape[0], self.max_length-returns_to_go.shape[1], 1), device=returns_to_go.device), returns_to_go],
            dim=1).to(dtype=torch.float32)
        timesteps = torch.cat(
                [torch.zeros((timesteps.shape[0], self.max_length-timesteps.shape[1]), device=timesteps.device), timesteps], dim=1
            ).to(dtype=torch.long)

        action_preds = self.forward(states, actions, returns_to_go, timesteps)

        return action_preds[0,-1]
