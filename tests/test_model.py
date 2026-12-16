import pytest
import torch

from loop_transformer.config import ModelConfig
from loop_transformer.model import BaselineTransformer


def _model() -> BaselineTransformer:
    torch.manual_seed(0)
    config = ModelConfig(
        name="standard-transformer",
        d_model=16,
        n_heads=4,
        n_layers=2,
        ffn_dim=32,
        max_sequence_length=5,
        dropout=0.0,
    )
    return BaselineTransformer(config, input_vocab_size=12, output_size=8)


def test_output_shape_and_parameter_count() -> None:
    model = _model()
    inputs = torch.randint(0, 12, (3, 5))

    logits = model(inputs)

    assert logits.shape == (3, 5, 8)
    assert model.parameter_count() == sum(parameter.numel() for parameter in model.parameters())
    assert model.parameter_count() > 0


def test_future_tokens_do_not_change_earlier_logits() -> None:
    model = _model()
    model.eval()
    inputs = torch.randint(0, 12, (2, 5))
    changed = inputs.clone()
    changed[:, -1] = (changed[:, -1] + 1) % 12

    original_logits = model(inputs)
    changed_logits = model(changed)

    torch.testing.assert_close(original_logits[:, :-1], changed_logits[:, :-1])
    assert not torch.equal(original_logits[:, -1], changed_logits[:, -1])


def test_rejects_sequence_longer_than_context() -> None:
    model = _model()

    with pytest.raises(ValueError, match="sequence length"):
        model(torch.zeros((1, 6), dtype=torch.long))
