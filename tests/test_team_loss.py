import pytest
import torch
import torch.multiprocessing as mp

from model.config import LossParams
from model.nnue import calculate_sf_loss
from model.team_loss import TeamLoss
from tests.test_ddp import _free_port

SIZE = 3
SHARE = 0.7


def _batch():
    torch.manual_seed(5)
    score = torch.randn(512, 1) * 300
    outcome = torch.randint(0, 3, (512, 1)).float() / 2
    values = score + torch.randn(SIZE, 512, 1) * 100
    return values, score, outcome


def _loss(values, score, outcome):
    return calculate_sf_loss(values, score, outcome, LossParams(), torch.tensor(1.0))


def _member(member, port, other_batch, results):
    values, score, outcome = _batch()
    if other_batch and member == 1:
        score = score + 1
    team = TeamLoss(SIZE, member, SHARE, port, torch.device("cpu"), warmup_steps=1)
    mine = values[member].clone().requires_grad_()
    try:
        loss = team(
            _loss(mine, score, outcome),
            mine,
            score,
            lambda v: _loss(v, score, outcome),
        )
        loss.backward()
        results[member] = (loss.item(), mine.grad)
    except RuntimeError as error:
        results[member] = str(error)


def _run(other_batch=False):
    with mp.Manager() as manager:
        results = manager.dict()
        mp.spawn(_member, (_free_port(), other_batch, results), nprocs=SIZE)
        return dict(results)


def test_gradients_are_those_of_the_common_loss():
    results = _run()

    values, score, outcome = _batch()
    values.requires_grad_()
    own = sum(_loss(v, score, outcome) for v in values)
    mean = _loss(values.mean(0), score, outcome)
    ((1 - SHARE) * own + SHARE * SIZE * mean).backward()
    for member in range(SIZE):
        loss, gradient = results[member]
        torch.testing.assert_close(gradient, values.grad[member])
        assert loss == pytest.approx(
            (
                (1 - SHARE) * _loss(values[member], score, outcome)
                + SHARE * SIZE * mean
            ).item()
        )


def test_other_batches_are_noticed():
    for result in _run(other_batch=True).values():
        assert "same batch" in result
