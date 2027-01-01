"""The penalty for active blocks of the first layer: what it counts, and where it presses."""

from types import SimpleNamespace

import pytest
import torch

from model import NNUE
from model.model import NNUEModel, active_block_share

T = 4 / 128


def test_share_counts_blocks_of_four():
    # all 0 | half of the threshold | at the threshold | far above it
    l0 = torch.zeros(1, 16)
    l0[0, 5] = T / 2
    l0[0, 8] = T
    l0[0, 12:] = 0.9
    assert active_block_share(l0, T).item() == pytest.approx((0 + 0.5 + 1 + 1) / 4)


def test_gradient_only_near_zero():
    l0 = torch.tensor(
        [[0.0, T / 2, 0.0, T / 4, 0.9, 0.1, 0.0, 0.0]], requires_grad=True
    )
    active_block_share(l0, T).backward()
    # only the largest output of the block that can still be switched off is pushed
    expected = torch.zeros(1, 8)
    expected[0, 1] = 1 / T / 2
    assert torch.allclose(l0.grad, expected)


def _forward(threshold):
    l0 = torch.zeros(2, 8)
    l0[0, 0] = 1.0
    model = SimpleNamespace(
        layer_stacks=lambda l0_, *_: l0_.sum(dim=1, keepdim=True),
        forward_ft=lambda *_: l0,
    )
    model.layer_stacks.stack_remap = torch.arange(4)
    return NNUEModel.forward(
        model, *(torch.zeros(1),) * 4, torch.tensor([0, 1]), True, True, threshold
    )


def test_model_returns_the_share_only_when_asked():
    assert torch.equal(_forward(0.0), torch.tensor([[1.0], [0.0]]))
    value, share = _forward(T)
    assert torch.equal(value, torch.tensor([[1.0], [0.0]]))
    assert share.item() == pytest.approx(1 / 4)


@pytest.mark.parametrize("penalty,training", [(0.0, True), (0.5, True), (0.5, False)])
def test_loss_takes_the_penalty_in_training_only(penalty, training):
    asked = []

    def model(*args):
        asked.append(args[-1])
        value = torch.zeros(2, 1)
        return (value, torch.tensor(0.25)) if args[-1] > 0 else value

    net = SimpleNamespace(
        config=SimpleNamespace(
            active_block_penalty=penalty,
            active_block_threshold=T,
            fake_quant_warmup_steps=0,
            use_fake_act_quantization=True,
            use_fake_weight_quantization=True,
        ),
        training=training,
        model=model,
        compute_loss_with_scorenet=lambda *_: torch.tensor(1.0),
    )
    loss = NNUE.compute_loss(net, (None,) * 7, 0)
    counts = penalty > 0 and training
    assert asked == [T if counts else 0.0]
    assert loss.item() == pytest.approx(1.0 + (penalty * 0.25 if counts else 0.0))
