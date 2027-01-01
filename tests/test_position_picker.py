import torch

from model.config import NNUEConfig
from model.nnue import NNUE
from model.position_picker import PositionPicker


def _slopes(size):
    """Most positions teach next to nothing, a few a lot."""
    torch.manual_seed(1)
    return torch.randn(size).pow(5) * 1e-3


def test_draw_has_the_right_size_and_no_bias():
    slope = _slopes(4096)
    values = torch.stack([slope, torch.ones(4096), torch.rand(4096)])
    picker = PositionPicker(share=0.25, floor=0.2, seed=7)

    total = torch.zeros(3, dtype=torch.float64)
    draws = 2000
    for _ in range(draws):
        index, weight = picker.draw(slope)
        assert index.numel() == 1024
        assert index.unique().numel() == 1024, "a position was drawn twice"
        assert weight.min() >= 1.0 - 1e-6
        total += (values[:, index] * weight).sum(1).double()

    mean = total / draws
    size = values.abs().double().sum(1)
    error = (mean - values.double().sum(1)).abs() / size
    assert error.max() < 5e-3, error


def test_steep_positions_are_drawn_more_often():
    slope = _slopes(4096)
    picker = PositionPicker(share=0.25, floor=0.2)
    probability = picker.probabilities(slope, 1024)

    assert abs(probability.sum().item() - 1024) < 1e-3
    order = slope.abs().argsort()
    assert torch.all(probability[order].diff() >= -1e-12)
    assert probability[order[-100:]].min() == 1.0
    assert probability.min() > 0.0


def _batch(size, model):
    features = model.input
    indices = torch.randint(0, features.NUM_INPUTS, (2, size, 20), dtype=torch.int32)
    padded = torch.full((2, size, features.MAX_ACTIVE_FEATURES), -1, dtype=torch.int32)
    padded[:, :, :20] = indices
    us = torch.randint(0, 2, (size, 1)).float()
    outcome = torch.randint(0, 3, (size, 1)).float() / 2
    score = torch.randn(size, 1) * 300
    stacks = torch.randint(0, model.num_ls_buckets, (size,))
    return us, 1 - us, padded[0], padded[1], outcome, score, stacks


def test_gradient_is_that_of_the_whole_batch_on_average():
    torch.manual_seed(3)
    config = NNUEConfig()
    config.model_config.L1 = 64
    config.loss_params.lambda_config.jitter_lambda_sample = 0.0
    config.loss_params.lambda_config.jitter_lambda_batch = 0.0
    nnue = NNUE(config, max_epoch=1, num_batches_per_epoch=1)
    batch = _batch(2048, nnue.model)
    weights = [p for p in nnue.model.layer_stacks.parameters() if p.requires_grad]

    def gradient():
        nnue.zero_grad()
        nnue.train_step(batch, 0, 0)["loss"].backward()
        return torch.cat([p.grad.flatten() for p in weights if p.grad is not None])

    whole = gradient()
    config.pick_share = 0.35
    draws = 100
    one = gradient()
    mean = one.clone()
    for _ in range(draws - 1):
        mean += gradient()
    mean /= draws

    def distance(x):
        return ((x - whole).norm() / whole.norm()).item()

    # A single draw is a noisy gradient, the mean of many is the gradient of the batch.
    assert distance(mean) < 0.25 * distance(one)
    assert distance(mean) < 0.05


def test_everything_is_kept_by_default():
    nnue = NNUE.__new__(NNUE)  # no heavy construction
    torch.nn.Module.__init__(nnue)
    nnue.config = NNUEConfig()
    batch = tuple(torch.rand(4, 1) for _ in range(7))
    same, weight = nnue.pick_positions(batch)
    assert same is batch
    assert weight is None
