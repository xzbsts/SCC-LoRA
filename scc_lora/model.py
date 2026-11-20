import math
from zipfile import is_zipfile

import torch
from torch import nn

from src.models import vision_transformer
from src.models.utils.modules import CrossAttentionBlock
from src.utils.tensors import trunc_normal_


class MeanSegmentLoRA(nn.Module):
    """Token-wise LoRA plus a residual shared by all tokens in one clip."""

    def __init__(self, dim, rank, alpha, segment_rank, segment_alpha,
                 dropout=0.0, segment_dropout=0.0, scale_init=1.0):
        super().__init__()
        self.scaling = alpha / rank
        self.segment_scaling = segment_alpha / segment_rank
        self.down = nn.Linear(dim, rank, bias=False)
        self.up = nn.Linear(rank, dim, bias=False)
        self.local_down = nn.Linear(dim, segment_rank, bias=False)
        self.local_up = nn.Linear(segment_rank, dim, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout else nn.Identity()
        self.local_dropout = nn.Dropout(segment_dropout) if segment_dropout else nn.Identity()
        self.local_scale = nn.Parameter(torch.tensor(float(scale_init)))
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.local_down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.local_up.weight)

    def forward(self, tokens):
        delta = self.up(self.dropout(self.down(tokens))) * self.scaling
        context = tokens.mean(dim=1, keepdim=True)
        local = self.local_up(self.local_dropout(self.local_down(context)))
        return delta + local * (self.local_scale * self.segment_scaling)


class AttentivePooler(nn.Module):
    """The original single-query, single-block classifier pooler."""

    def __init__(self, dim, heads):
        super().__init__()
        self.query_tokens = nn.Parameter(torch.zeros(1, 1, dim))
        self.cross_attention_block = CrossAttentionBlock(dim=dim, num_heads=heads, qkv_bias=True)
        trunc_normal_(self.query_tokens, std=0.02)
        self.apply(self._init_weights)
        # CrossAttention.forward bypasses this projection. Keep its weights for legacy checkpoints.
        self.cross_attention_block.xattn.proj.requires_grad_(False)
        with torch.no_grad():
            self.cross_attention_block.mlp.fc2.weight.div_(math.sqrt(2.0))

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, tokens):
        query = self.query_tokens.expand(tokens.shape[0], -1, -1)
        return self.cross_attention_block(query, tokens)


class AttentiveClassifier(nn.Module):
    def __init__(self, dim, heads, classes):
        super().__init__()
        self.pooler = AttentivePooler(dim, heads)
        self.linear = nn.Linear(dim, classes)

    def forward(self, tokens):
        return self.linear(self.pooler(tokens).flatten(1))


def read_checkpoint(path, *, map_location="cpu"):
    return torch.load(path, map_location=map_location, weights_only=True, mmap=is_zipfile(path))


def strip_prefixes(state, prefixes):
    cleaned = {}
    for key, value in state.items():
        while prefix := next((prefix for prefix in prefixes if key.startswith(prefix)), None):
            key = key[len(prefix):]
        cleaned[key] = value
    return cleaned


class SCCLoRA(nn.Module):
    def __init__(self, backbone, classes, adapter):
        super().__init__()
        self.backbone = backbone.requires_grad_(False)
        self.adapter_config = adapter
        self.classifier = AttentiveClassifier(backbone.embed_dim, backbone.num_heads, classes)
        self.layers = tuple(sorted(adapter["layers"]))
        self.targets = tuple(adapter["targets"])
        if (not self.layers or len(set(self.layers)) != len(self.layers)
                or not all(0 <= index < len(backbone.blocks) for index in self.layers)):
            raise ValueError("Invalid LoRA layer indices.")
        if not self.targets or len(set(self.targets)) != len(self.targets) or set(self.targets) - {"q", "k", "v", "proj"}:
            raise ValueError("Invalid LoRA attention targets.")
        if min(adapter["rank"], adapter["segment_rank"]) < 1:
            raise ValueError("Both LoRA ranks must be positive.")
        for layer in self.layers:
            attention = backbone.blocks[layer].attn
            for target in self.targets:
                setattr(attention, f"{target}_lora", MeanSegmentLoRA(
                    backbone.embed_dim, adapter["rank"], adapter["alpha"],
                    adapter["segment_rank"], adapter["segment_alpha"],
                    adapter.get("dropout", 0.0), adapter.get("segment_dropout", 0.0),
                    adapter.get("scale_init", 1.0),
                ))

    def forward(self, clips):
        # Original aggregation order: segment, then batch, then tokens per clip.
        batch, segments = clips.shape[:2]
        tokens = self.backbone(clips.transpose(0, 1).flatten(0, 1))
        tokens = tokens.reshape(segments, batch, *tokens.shape[1:])
        return self.classifier(tokens.transpose(0, 1).flatten(1, 2))

    def adapter_modules(self):
        for layer in self.layers:
            for target in self.targets:
                attribute = f"{target}_lora"
                yield str(layer), attribute, getattr(self.backbone.blocks[layer].attn, attribute)

    def task_state(self):
        state = {}
        for layer, attribute, module in self.adapter_modules():
            state.setdefault(layer, {})[attribute] = module.state_dict()
        cfg = self.adapter_config
        return {
            "classifier": self.classifier.state_dict(),
            "classifier_head": "attentive",
            "classifier_num_queries": 1,
            "classifier_query_pool": "concat",
            "encoder_attention_lora": state,
            "adapter_mode": "attention",
            "adapter_variant": "lora",
            "adapter_layers": list(self.layers),
            "adapter_targets": list(self.targets),
            "adapter_bottleneck_dim": cfg["rank"],
            "adapter_alpha": cfg["alpha"],
            "adapter_dropout": cfg.get("dropout", 0.0),
            "segment_lora_pool": "mean",
            "segment_lora_rank": cfg["segment_rank"],
            "segment_lora_alpha": cfg["segment_alpha"],
            "segment_lora_dropout": cfg.get("segment_dropout", 0.0),
            "segment_lora_context_mode": "segment",
            "segment_lora_context_norm": False,
            "segment_lora_scale_init": cfg.get("scale_init", 1.0),
            "segment_lora_enable": True,
        }

    def load_task_state(self, checkpoint):
        expected = self.task_state()
        for name in ("classifier_head", "classifier_num_queries", "adapter_mode", "adapter_variant",
                     "adapter_bottleneck_dim", "adapter_alpha", "segment_lora_rank", "segment_lora_alpha",
                     "segment_lora_pool", "segment_lora_context_mode", "segment_lora_context_norm"):
            if checkpoint.get(name) is not None and checkpoint[name] != expected[name]:
                raise ValueError(f"Checkpoint {name}={checkpoint[name]!r}, expected {expected[name]!r}.")
        incoming = {str(key): value for key, value in checkpoint["encoder_attention_lora"].items()}
        wanted = expected["encoder_attention_lora"]
        if set(incoming) != set(wanted) or any(set(incoming[key]) != set(wanted[key]) for key in wanted):
            raise ValueError("Checkpoint does not match the configured LoRA layers and targets.")
        self.classifier.load_state_dict(strip_prefixes(checkpoint["classifier"], ("module.",)), strict=True)
        for layer, attribute, module in self.adapter_modules():
            module.load_state_dict(incoming[layer][attribute], strict=True)


def build_model(config, device):
    source = config["backbone"]
    constructor = getattr(vision_transformer, source["name"])
    with torch.device("meta"):
        backbone = constructor(
            img_size=config["data"]["resolution"],
            num_frames=config["data"]["frames_per_clip"],
            patch_size=source["patch_size"],
            tubelet_size=source["tubelet_size"],
            uniform_power=source.get("uniform_power", True),
        )
    checkpoint = read_checkpoint(source["checkpoint"])
    key = source.get("checkpoint_key", "target_encoder")
    state = checkpoint[key] if key in checkpoint else checkpoint["encoder"]
    state = strip_prefixes(state, ("module.", "backbone."))
    # Attention also accepts the upstream, fused QKV tensor names.
    backbone.load_state_dict(state, strict=True, assign=True)
    model = SCCLoRA(backbone, len(config["labels"]), config["lora"])
    return model.to(device)
