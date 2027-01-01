import torch
from torch import Tensor


class PositionPicker:
    """Picks the positions of a batch that teach the network something.

    At most positions the network already says what the label says, so their gradient is next to
    nothing. A position is drawn with a probability in proportion to the slope of its loss and
    counts 1 / probability times, so that on average the gradient is that of the whole batch.
    """

    def __init__(self, share: float, floor: float, seed: int = 0):
        """``share``: part of the batch to learn from. ``floor``: a position whose slope is 0 is
        drawn as often as one with ``floor`` times the mean slope, which bounds the weights."""
        if not 0.0 < share <= 1.0:
            raise ValueError(
                f"the share of the positions must be in (0, 1], got {share}"
            )
        if floor <= 0.0:
            raise ValueError(f"the floor must be positive, got {floor}")
        self.share = share
        self.floor = floor
        self.seed = seed
        self._generator = None

    def probabilities(self, slope: Tensor, count: int) -> Tensor:
        """min(1, c * (|slope| + floor * mean)), with c such that they add up to ``count``."""
        size = slope.abs().double()
        size = size + self.floor * size.mean() + torch.finfo(torch.float64).tiny
        scale = count / size.sum()
        # Positions that are drawn for certain leave more for the others.
        for _ in range(10):
            certain = scale * size >= 1.0
            rest = (size * ~certain).sum().clamp(min=1e-300)
            scale = (count - certain.sum()) / rest
        return (scale * size).clamp(max=1.0)

    def draw(self, slope: Tensor) -> tuple[Tensor, Tensor]:
        """Indices of the drawn positions, and the weight of each."""
        size = slope.numel()
        count = max(1, round(self.share * size))
        if self._generator is None:
            self._generator = torch.Generator(device=slope.device)
            self._generator.manual_seed(self.seed)
        upto = self.probabilities(slope.view(-1), count).cumsum(0)
        upto = upto * (count / upto[-1])
        probability = upto.diff(prepend=upto.new_zeros(1))
        # One point in every step of the running sum: always ``count`` positions, each with its
        # probability, and hardly any noise from the draw itself.
        start = torch.rand(
            1, generator=self._generator, device=slope.device, dtype=torch.float64
        )
        points = start + torch.arange(count, device=slope.device)
        index = torch.searchsorted(upto, points, right=True).clamp_(max=size - 1)
        return index, (1.0 / probability[index]).float()
