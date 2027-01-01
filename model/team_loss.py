import datetime
from collections.abc import Callable

import torch
import torch.distributed as dist
from torch import Tensor

CHECK_EVERY = 1000


class TeamLoss:
    """Lets several networks learn as one team, for an engine that evaluates with each of them in
    turn: what counts there is less how good one network is than how good their mean is.

    Every network has its own training on its own GPU, all see the same batches, and each learns

        (1 - share) * loss(own values) + share * size * loss(mean of all values)

    The values of the others come over the GPUs and carry no gradient. So all trainings together
    follow the gradient of (1 - share) * (sum of all losses) + share * size * (loss of the mean).
    """

    def __init__(
        self,
        size: int,
        member: int,
        share: float,
        port: int,
        device: torch.device,
        warmup_steps: int = 2000,
    ):
        """``member``: number of this network, from 0 on. ``share`` rises from 0 over the warm-up."""
        if not 0.0 < share <= 1.0:
            raise ValueError(f"the team's share of the loss must be in (0, 1]: {share}")
        self.size = size
        self.member = member
        self.share = share
        self.warmup_steps = warmup_steps
        self.step = 0
        # A process group of its own: the default one would turn the training into a DDP rank.
        timeout = datetime.timedelta(minutes=20)
        store = dist.TCPStore("127.0.0.1", port, size, member == 0, timeout=timeout)
        if device.type == "cuda":
            options = dist.ProcessGroupNCCL.Options()
            options._timeout = timeout
            self.group = dist.ProcessGroupNCCL(store, member, size, options)
        else:
            self.group = dist.ProcessGroupGloo(store, member, size, timeout)

    def _gather(self, mine: Tensor) -> list[Tensor]:
        everyone = [torch.empty_like(mine) for _ in range(self.size)]
        self.group.allgather([everyone], [mine]).wait()
        return everyone

    def __call__(
        self,
        own_loss: Tensor,
        values: Tensor,
        score: Tensor,
        loss_of: Callable[[Tensor], Tensor],
    ) -> Tensor:
        """``values``: this network's, with gradient. ``score``: the labels of the batch.
        ``loss_of``: the loss of any values on this batch."""
        if self.step % CHECK_EVERY == 0:
            sums = self._gather(score.sum().view(1))
            if any(s != sums[0] for s in sums):
                raise RuntimeError("the networks of the team do not see the same batch")

        everyone = self._gather(values.detach().contiguous())
        everyone[self.member] = values
        mean_loss = loss_of(sum(everyone) / self.size)

        if self.step % CHECK_EVERY == 0:
            print(
                f"Team step {self.step}: loss of network {self.member} {own_loss.item():.6f}, "
                f"of the mean of all {self.size} {mean_loss.item():.6f}",
                flush=True,
            )
        self.step += 1
        share = self.share * min(1.0, self.step / max(1, self.warmup_steps))
        return (1.0 - share) * own_loss + share * self.size * mean_loss
