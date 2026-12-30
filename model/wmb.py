import math
import torch
import torch.nn.functional as F
from torch import nn
from .model_minimind import RMSNorm, apply_rotary_pos_emb, repeat_kv


class WeightModulatedBlock(nn.Module):
    """
    A lightweight, attention-like block in which the input directly modulates
    the network's weights.

    Design: the input x is projected to a query q and a value v (no separate
    key). The value v serves as both the key and the value, so the attention
    is computed as:

        o = W_o * Norm(q v^T / sqrt(d)) v

    The softmax is replaced by a normalization over the key dimension (RMSNorm
    by default, or max/L1 norm via config.wmb_norm), which is cheaper (no exp)
    and keeps the block lighter than standard attention. The block caches only
    the value (past_value), analogous to standard attention's past_key_value but
    without the key.
    """

    def __init__(self, config):
        super().__init__()
        d = config.hidden_size
        self.num_key_value_heads = config.num_attention_heads if config.num_key_value_heads is None else config.num_key_value_heads
        self.n_local_heads = config.num_attention_heads
        self.n_local_kv_heads = self.num_key_value_heads
        self.n_rep = self.n_local_heads // self.n_local_kv_heads
        self.head_dim = config.head_dim
        self.is_causal = True
        self.eps = config.rms_norm_eps
        self.wmb_norm = config.wmb_norm
        self.q_proj = nn.Linear(d, self.n_local_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d, self.n_local_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_local_heads * self.head_dim, d, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.dropout = config.dropout

    def forward(self, x, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):
        bsz, seq_len, _ = x.shape
        xq, xv = self.q_proj(x), self.v_proj(x)
        xq = xq.view(bsz, seq_len, self.n_local_heads, self.head_dim)
        xv = xv.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        xq = self.q_norm(xq)
        cos, sin = position_embeddings
        xq = apply_rotary_pos_emb(xq, xq, cos, sin)[0]
        if past_key_value is not None:
            xv = torch.cat([past_key_value, xv], dim=1)
        past_value = xv if use_cache else None
        xq = xq.transpose(1, 2)
        xv = repeat_kv(xv, self.n_rep).transpose(1, 2)
        scores = (xq @ xv.transpose(-2, -1)).float() / math.sqrt(self.head_dim)
        # valid-position mask (causal + attention); past keys are always valid
        mask = torch.ones_like(scores)
        if self.is_causal:
            mask[:, :, :, -seq_len:] = torch.ones_like(scores[:, :, :, -seq_len:]).tril()
        if attention_mask is not None:
            mask = mask * attention_mask.unsqueeze(1).unsqueeze(2)
        # Zero out invalid positions so they contribute neither to the output nor
        # to the normalization; the norm is then taken over valid positions only,
        # which keeps the factor consistent across sequence lengths (KV-cache correctness)
        scores = scores * mask
        scores = self._normalize_scores(scores, mask)
        output = self.attn_dropout(scores.type_as(xq)) @ xv
        output = output.transpose(1, 2).reshape(bsz, seq_len, -1)
        output = self.resid_dropout(self.o_proj(output))
        return output, past_value

    def _normalize_scores(self, scores, mask):
        # scores are already zeroed at invalid positions; the norm is taken over
        # valid positions only (mask.sum() is the count of valid positions).
        if self.wmb_norm == "rms":
            norm = (scores.pow(2).sum(-1, keepdim=True) / mask.sum(-1, keepdim=True)).sqrt() + self.eps
        elif self.wmb_norm == "max":
            norm = scores.abs().max(-1, keepdim=True).values + self.eps
        elif self.wmb_norm == "l1":
            norm = scores.abs().sum(-1, keepdim=True) / mask.sum(-1, keepdim=True) + self.eps
        else:
            raise ValueError(f"Unknown wmb_norm: {self.wmb_norm}")
        return scores / norm
