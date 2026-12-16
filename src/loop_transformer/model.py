"""Small Transformer components used by the baseline and later comparisons."""

import torch
from torch import nn
from torch.nn import functional as F

from loop_transformer.config import ModelConfig


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.projection = nn.Linear(config.d_model, config.d_model, bias=False)
        self.attention_dropout = nn.Dropout(config.dropout)
        self.output_dropout = nn.Dropout(config.dropout)

    def forward(self, hidden: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, _ = hidden.shape
        qkv = self.qkv(hidden).reshape(
            batch_size,
            sequence_length,
            3,
            self.n_heads,
            self.head_dim,
        )
        query, key, value = qkv.permute(2, 0, 3, 1, 4)

        scores = (query @ key.transpose(-2, -1)) / self.head_dim**0.5
        scores = scores.masked_fill(causal_mask, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        weights = self.attention_dropout(weights)

        attended = (weights @ value).transpose(1, 2).contiguous()
        attended = attended.reshape(batch_size, sequence_length, -1)
        return self.output_dropout(self.projection(attended))


class FeedForward(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.input_projection = nn.Linear(config.d_model, config.ffn_dim)
        self.output_projection = nn.Linear(config.ffn_dim, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        hidden = F.gelu(self.input_projection(hidden))
        hidden = self.dropout(hidden)
        return self.output_projection(hidden)


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.d_model)
        self.attention = CausalSelfAttention(config)
        self.feed_forward_norm = nn.LayerNorm(config.d_model)
        self.feed_forward = FeedForward(config)
        self.feed_forward_dropout = nn.Dropout(config.dropout)

    def forward(self, hidden: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
        hidden = hidden + self.attention(self.attention_norm(hidden), causal_mask)
        hidden = hidden + self.feed_forward_dropout(
            self.feed_forward(self.feed_forward_norm(hidden))
        )
        return hidden


class _TransformerCore(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        input_vocab_size: int,
        output_size: int,
    ) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(input_vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(config.max_sequence_length, config.d_model)
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.final_norm = nn.LayerNorm(config.d_model)
        self.output_head = nn.Linear(config.d_model, output_size)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _embed(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch_size, sequence_length]")
        sequence_length = input_ids.shape[1]
        if not 1 <= sequence_length <= self.config.max_sequence_length:
            raise ValueError(f"sequence length must be in [1, {self.config.max_sequence_length}]")

        positions = torch.arange(sequence_length, device=input_ids.device)
        hidden = self.token_embedding(input_ids) + self.position_embedding(positions)
        hidden = self.embedding_dropout(hidden)

        causal_mask = torch.triu(
            torch.ones(
                (sequence_length, sequence_length),
                dtype=torch.bool,
                device=input_ids.device,
            ),
            diagonal=1,
        )
        return hidden, causal_mask

    def _project(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.output_head(self.final_norm(hidden))

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


class BaselineTransformer(_TransformerCore):
    """Decoder-only Transformer that predicts the output symbol at the last position."""

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        hidden, causal_mask = self._embed(input_ids)
        for block in self.blocks:
            hidden = block(hidden, causal_mask)
        return self._project(hidden)


class LoopedTransformer(_TransformerCore):
    """Transformer that repeats a contiguous shared block with direct or gated updates."""

    def __init__(
        self,
        config: ModelConfig,
        input_vocab_size: int,
        output_size: int,
    ) -> None:
        super().__init__(config, input_vocab_size, output_size)
        if config.name != "looped-transformer":
            raise ValueError("LoopedTransformer requires a looped-transformer configuration")

        self.gate_network: nn.Module | None = None
        if config.update == "gated":
            self.gate_network = nn.Sequential(
                nn.Linear(2 * config.d_model, config.d_model),
                nn.GELU(),
                nn.Linear(config.d_model, 1),
            )
            self.gate_network.apply(self._init_weights)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        hidden, causal_mask = self._embed(input_ids)
        shared_start = self.config.shared_layer_start
        shared_end = shared_start + self.config.shared_layer_count

        for block in self.blocks[:shared_start]:
            hidden = block(hidden, causal_mask)

        shared_blocks = self.blocks[shared_start:shared_end]
        for _ in range(self.config.num_loops):
            previous = hidden
            candidate = previous
            for block in shared_blocks:
                candidate = block(candidate, causal_mask)

            if self.config.update == "direct":
                hidden = candidate
            else:
                if self.gate_network is None:
                    raise RuntimeError("gated update requires a gate network")
                gate_input = torch.cat((previous, candidate), dim=-1)
                gate = torch.sigmoid(self.gate_network(gate_input))
                hidden = (1 - gate) * previous + gate * candidate

        for block in self.blocks[shared_end:]:
            hidden = block(hidden, causal_mask)
        return self._project(hidden)


TransformerModel = BaselineTransformer | LoopedTransformer


def build_model(
    config: ModelConfig,
    input_vocab_size: int,
    output_size: int,
) -> TransformerModel:
    if config.name == "standard-transformer":
        return BaselineTransformer(config, input_vocab_size, output_size)
    if config.name == "looped-transformer":
        return LoopedTransformer(config, input_vocab_size, output_size)
    raise ValueError(f"unsupported model: {config.name!r}")
