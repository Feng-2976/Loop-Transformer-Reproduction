from dataclasses import replace

import pytest
import torch
from torch import nn

from loop_transformer.config import ModelConfig
from loop_transformer.model import (
    BaselineTransformer,
    LoopedTransformer,
    build_model,
)


def _looped_config(update: str = "direct", num_loops: int = 2) -> ModelConfig:
    return ModelConfig(
        name="looped-transformer",
        d_model=16,
        n_heads=4,
        n_layers=4,
        ffn_dim=32,
        max_sequence_length=6,
        dropout=0.0,
        shared_layer_start=1,
        shared_layer_count=2,
        num_loops=num_loops,
        update=update,
    )


class RecordingBlock(nn.Module):
    def __init__(self, name: str, calls: list[str]) -> None:
        super().__init__()
        self.name = name
        self.calls = calls

    def forward(self, hidden: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
        self.calls.append(self.name)
        return hidden


class AddBlock(nn.Module):
    def __init__(self, increment: float) -> None:
        super().__init__()
        self.increment = increment

    def forward(self, hidden: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
        return hidden + self.increment


class ConstantGate(nn.Module):
    def __init__(self, logit: float) -> None:
        super().__init__()
        self.logit = logit

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        shape = (*hidden.shape[:-1], 1)
        return torch.full(shape, self.logit, device=hidden.device)


def test_one_direct_loop_matches_standard_transformer() -> None:
    looped_config = _looped_config(update="direct", num_loops=1)
    standard_config = replace(
        looped_config,
        name="standard-transformer",
        shared_layer_start=0,
        shared_layer_count=0,
        num_loops=1,
        update="none",
    )
    torch.manual_seed(0)
    looped = LoopedTransformer(looped_config, input_vocab_size=12, output_size=8)
    standard = BaselineTransformer(standard_config, input_vocab_size=12, output_size=8)
    standard.load_state_dict(looped.state_dict())
    looped.eval()
    standard.eval()
    inputs = torch.randint(0, 12, (3, 6))

    torch.testing.assert_close(looped(inputs), standard(inputs))


def test_shared_range_is_repeated_while_outer_blocks_run_once() -> None:
    config = _looped_config(update="direct", num_loops=3)
    model = LoopedTransformer(config, input_vocab_size=12, output_size=8)
    calls: list[str] = []
    model.blocks = nn.ModuleList(
        [RecordingBlock(f"block-{index}", calls) for index in range(config.n_layers)]
    )
    model.eval()

    model(torch.zeros((1, 6), dtype=torch.long))

    assert calls == [
        "block-0",
        "block-1",
        "block-2",
        "block-1",
        "block-2",
        "block-1",
        "block-2",
        "block-3",
    ]


@pytest.mark.parametrize("gate_logit", [-50.0, 0.0, 50.0])
def test_gated_update_blends_previous_and_candidate_states(gate_logit: float) -> None:
    config = replace(
        _looped_config(update="gated", num_loops=2),
        n_layers=3,
        shared_layer_start=1,
        shared_layer_count=1,
    )
    model = LoopedTransformer(config, input_vocab_size=12, output_size=8)
    model.blocks = nn.ModuleList([AddBlock(0.0), AddBlock(1.0), AddBlock(0.0)])
    model.gate_network = ConstantGate(gate_logit)
    model.eval()
    inputs = torch.randint(0, 12, (2, 6))

    captured: dict[str, torch.Tensor] = {}
    hook = model.final_norm.register_forward_pre_hook(
        lambda module, args: captured.setdefault("hidden", args[0].detach())
    )
    with torch.no_grad():
        model(inputs)
        hook.remove()

        positions = torch.arange(inputs.shape[1])
        initial = model.token_embedding(inputs) + model.position_embedding(positions)
        gate = torch.sigmoid(torch.tensor(gate_logit))
        expected = initial + 2 * gate
    torch.testing.assert_close(captured["hidden"], expected)


def test_build_model_returns_configured_variant() -> None:
    assert isinstance(
        build_model(_looped_config("direct"), input_vocab_size=12, output_size=8),
        LoopedTransformer,
    )
    gated = build_model(_looped_config("gated"), input_vocab_size=12, output_size=8)
    assert isinstance(gated, LoopedTransformer)
    assert gated.gate_network is not None


def test_forward_with_diagnostics_preserves_logits_and_reports_direct_updates() -> None:
    config = replace(
        _looped_config(update="direct", num_loops=2),
        n_layers=3,
        shared_layer_start=1,
        shared_layer_count=1,
    )
    model = LoopedTransformer(config, input_vocab_size=12, output_size=8)
    model.blocks = nn.ModuleList([AddBlock(0.0), AddBlock(1.0), AddBlock(0.0)])
    model.eval()
    inputs = torch.randint(0, 12, (2, 6))

    with torch.inference_mode():
        logits = model(inputs)
        diagnostic_logits, diagnostics = model.forward_with_diagnostics(inputs)

    torch.testing.assert_close(diagnostic_logits, logits)
    assert [entry["loop"] for entry in diagnostics] == [1, 2]
    state_step_norm = config.d_model**0.5
    for entry in diagnostics:
        assert entry["candidate_change_norm"] == pytest.approx(state_step_norm, abs=1e-5)
        assert entry["effective_update_norm"] == pytest.approx(state_step_norm, abs=1e-5)
        assert entry["effective_update_ratio"] == pytest.approx(1.0, abs=1e-5)
        assert "gate_mean" not in entry


def test_gated_diagnostics_report_gate_distribution_and_effective_update() -> None:
    config = replace(
        _looped_config(update="gated", num_loops=2),
        n_layers=3,
        shared_layer_start=1,
        shared_layer_count=1,
    )
    model = LoopedTransformer(config, input_vocab_size=12, output_size=8)
    model.blocks = nn.ModuleList([AddBlock(0.0), AddBlock(1.0), AddBlock(0.0)])
    model.gate_network = ConstantGate(0.0)
    model.eval()

    with torch.inference_mode():
        _, diagnostics = model.forward_with_diagnostics(torch.zeros((2, 6), dtype=torch.long))

    assert len(diagnostics) == 2
    state_step_norm = config.d_model**0.5
    for entry in diagnostics:
        assert entry["candidate_change_norm"] == pytest.approx(state_step_norm, abs=1e-5)
        assert entry["effective_update_norm"] == pytest.approx(0.5 * state_step_norm, abs=1e-5)
        assert entry["effective_update_ratio"] == pytest.approx(0.5, abs=1e-5)
        assert entry["gate_mean"] == pytest.approx(0.5, abs=1e-6)
        assert entry["gate_std"] == pytest.approx(0.0, abs=1e-6)
        assert entry["gate_saturation_ratio"] == 0.0


def test_rejects_shared_range_beyond_unique_layers() -> None:
    with pytest.raises(ValueError, match="shared layer range"):
        replace(_looped_config(), shared_layer_start=3, shared_layer_count=2)
