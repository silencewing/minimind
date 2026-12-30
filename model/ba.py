import math
import torch
from torch import nn
from transformers.activations import ACT2FN
from .model_minimind import RMSNorm, repeat_kv


class BottleneckAttention(nn.Module):
    """Non-standard attention block: q·vᵀ + nonlinearity + T-agnostic reduction.

    The input is projected to a query q and a value v (no separate key). The
    value v serves as both the key and the value, so the scores are computed as
    q·vᵀ. The softmax is replaced by a nonlinearity, and the sequence dimension
    T_total is reduced to the head dimension d_k via a masked mean pooling
    (T-agnostic) followed by a linear layer. This is lighter than standard
    attention (no softmax, no separate key projection, no matmul with v) and,
    unlike a fixed-size linear reduction, supports arbitrary sequence lengths.
    The block caches only the value (past_value), analogous to standard attention's
    past_key_value but without the key.
    """
    def __init__(self, config):
        super().__init__()
        self.n_local_heads = config.ba_heads
        self.n_local_kv_heads = config.ba_kv_heads if config.ba_kv_heads is not None else config.ba_heads
        self.n_rep = self.n_local_heads // self.n_local_kv_heads
        self.head_dim_k = config.ba_dim // self.n_local_heads
        self.is_causal = True
        self.q_proj = nn.Linear(config.hidden_size, self.n_local_heads * self.head_dim_k, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.n_local_kv_heads * self.head_dim_k, bias=False)
        self.o_proj = nn.Linear(self.n_local_heads * self.head_dim_k, config.hidden_size, bias=False)
        self.v_norm = RMSNorm(self.head_dim_k, eps=config.rms_norm_eps)
        self.score_linear = nn.Linear(1, self.head_dim_k, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.dropout = config.dropout

    def forward(self, x, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):
        bsz, seq_len, _ = x.shape
        xq = self.q_proj(x).view(bsz, seq_len, self.n_local_heads, self.head_dim_k)
        xv = self.v_proj(x).view(bsz, seq_len, self.n_local_kv_heads, self.head_dim_k)
        xv = self.v_norm(xv)
        if past_key_value is not None:
            xv = torch.cat([past_key_value, xv], dim=1)
        past_value = xv if use_cache else None
        xq = xq.transpose(1, 2)
        xv = repeat_kv(xv, self.n_rep).transpose(1, 2)
        scores = (xq @ xv.transpose(-2, -1)).float() / math.sqrt(self.head_dim_k)
        # valid-position mask (causal + attention); past keys are always valid
        mask = torch.ones_like(scores)
        if self.is_causal:
            mask[:, :, :, -seq_len:] = torch.ones_like(scores[:, :, :, -seq_len:]).tril()
        if attention_mask is not None:
            mask = mask * attention_mask.unsqueeze(1).unsqueeze(2)
        scores = self.act_fn(scores * mask)
        # T-agnostic masked mean over T_total (valid positions only)
        valid_count = mask.sum(dim=-1, keepdim=True) + 1e-8
        scores = scores.sum(dim=-1, keepdim=True) / valid_count  # (B, H, T, 1)
        scores = self.score_linear(scores)  # Linear(1, d_k) -> (B, H, T, d_k)
        scores = scores.transpose(1, 2).reshape(bsz, seq_len, -1)
        output = self.resid_dropout(self.o_proj(scores))
        return output, past_value
