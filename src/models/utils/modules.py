# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# NOTE: This file intentionally keeps the repo's existing Attention/LoRA
# integration (q_proj/k_proj/v_proj + optional q_lora/k_lora/v_lora/proj_lora),
# and only adds the missing causal mask utilities + ACBlock API needed by
# `src/models/predictor_ac.py`.

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_action_block_causal_attention_mask(T, H, W, add_tokens=1):
    """
    Upstream-style block-causal attention mask.

    IMPORTANT (PyTorch SDPA semantics):
      - bool attn_mask uses True for "keep / attend" and False for "mask out".

    Layout per time step:
      [add_tokens (action/state[/extrinsics]) , H*W patch tokens]
    """
    N_T = int(add_tokens) + (int(H) * int(W))
    N = int(T) * N_T
    mask = torch.zeros((N, N), dtype=torch.bool)
    mask_block = torch.ones((N_T, N_T), dtype=torch.bool)
    local_window_time = int(T)

    for t1 in range(int(T)):
        for t2 in range(max(0, t1 - local_window_time + 1), t1 + 1):
            mask[t1 * N_T : (t1 + 1) * N_T, t2 * N_T : (t2 + 1) * N_T] = mask_block
    return mask


class MLP(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.GELU,
        drop=0.0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=False,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        use_sdpa=True,
    ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim**-0.5

        # Split projections (this repo's current backbone expects these names)
        self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.k_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.v_proj = nn.Linear(dim, dim, bias=qkv_bias)

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop_prob = float(proj_drop)
        self.proj_drop = nn.Dropout(proj_drop)
        self.use_sdpa = use_sdpa

        # Optional LoRA hooks (attached externally)
        self.q_lora = None
        self.k_lora = None
        self.v_lora = None
        self.proj_lora = None

    def forward(self, x, mask=None, attn_mask=None):
        B, N, C = x.shape
        head_dim = C // self.num_heads

        def _reshape_proj(proj_out):
            return proj_out.reshape(B, N, self.num_heads, head_dim).permute(0, 2, 1, 3)

        q_linear = self.q_proj(x)
        if self.q_lora is not None:
            q_linear = q_linear + self.q_lora(x)
        q = _reshape_proj(q_linear)

        k_linear = self.k_proj(x)
        if self.k_lora is not None:
            k_linear = k_linear + self.k_lora(x)
        k = _reshape_proj(k_linear)

        v_linear = self.v_proj(x)
        if self.v_lora is not None:
            v_linear = v_linear + self.v_lora(x)
        v = _reshape_proj(v_linear)

        if self.use_sdpa:
            with torch.backends.cuda.sdp_kernel():
                x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=self.proj_drop_prob)
                attn = None
        else:
            attn = (q @ k.transpose(-2, -1)) * self.scale  # [B, heads, N, N]
            if attn_mask is not None:
                if attn_mask.dtype == torch.bool:
                    # SDPA-style bool mask: True=keep, False=mask out.
                    attn = attn.masked_fill(~attn_mask, float("-inf"))
                else:
                    attn = attn + attn_mask
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = attn @ v

        x = x.transpose(1, 2).reshape(B, N, C)
        proj_input = x
        proj_linear = self.proj(proj_input)
        if self.proj_lora is not None:
            proj_linear = proj_linear + self.proj_lora(proj_input)
        x = self.proj_drop(proj_linear)
        return x, attn

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        # Support loading checkpoints that store combined qkv weights/bias.
        def _maybe_convert_qkv(suffix):
            key = prefix + f"qkv.{suffix}"
            if key not in state_dict:
                return
            tensor = state_dict.pop(key)
            if suffix == "bias" and self.q_proj.bias is None:
                return
            if tensor.shape[0] % 3 != 0:
                error_msgs.append(f"Invalid shape for {key}: {tuple(tensor.shape)}")
                return
            chunks = tensor.chunk(3, dim=0)
            names = ("q_proj", "k_proj", "v_proj")
            for chunk, name in zip(chunks, names):
                state_dict[prefix + f"{name}.{suffix}"] = chunk.contiguous()

        _maybe_convert_qkv("weight")
        _maybe_convert_qkv("bias")

        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )


class Block(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=False,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
        grid_size=None,
        grid_depth=None,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
        )

        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
        )

    def forward(self, x, return_attention=False, mask=None, attn_mask=None, **kwargs):
        y, attn = self.attn(self.norm1(x), mask=mask, attn_mask=attn_mask)
        if return_attention:
            return attn
        x = x + y
        x = x + self.mlp(self.norm2(x))
        return x


class ACBlock(Block):
    """
    Minimal API-compatible block for `src/models/predictor_ac.py`.
    We keep the same parameter naming/structure as Block so checkpoints load cleanly,
    and accept the extra kwargs (T/H/W/action_tokens/use_rope/drop_path...) without failing.
    """

    def __init__(
        self,
        use_rope=False,
        grid_size=None,
        dim=1024,
        num_heads=16,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        drop=0.0,
        act_layer=nn.GELU,
        wide_silu=True,
        attn_drop=0.0,
        drop_path=0.0,
        norm_layer=nn.LayerNorm,
        **kwargs,
    ):
        super().__init__(
            dim=dim,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            drop=drop,
            attn_drop=attn_drop,
            act_layer=act_layer,
            norm_layer=norm_layer,
            grid_size=grid_size,
        )


class CrossAttention(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=12,
        qkv_bias=False,
        use_sdpa=True,
    ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, int(dim * 2), bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.use_sdpa = use_sdpa

    def forward(self, q, x):
        B, n, C = q.shape
        q = self.q(q).reshape(B, n, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)

        B, N, C = x.shape
        kv = self.kv(x).reshape(B, N, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]

        if self.use_sdpa:
            with torch.backends.cuda.sdp_kernel():
                q = F.scaled_dot_product_attention(q, k, v)
        else:
            xattn = (q @ k.transpose(-2, -1)) * self.scale
            xattn = xattn.softmax(dim=-1)
            q = xattn @ v

        q = q.transpose(1, 2).reshape(B, n, C)
        return q


class CrossAttentionBlock(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=False,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.xattn = CrossAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias)
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer)

    def forward(self, q, x):
        y = self.xattn(q, self.norm1(x))
        q = q + y
        q = q + self.mlp(self.norm2(q))
        return q
