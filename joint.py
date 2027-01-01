"""joint.py: several networks learn together, one on each card, all on the same batches (feed.py), so that their MEAN gets good and not only each of them (our engine plays with a turn of networks).
Loss of network k = (1-RHO) * loss(its own value) + RHO * m * loss(mean of all m values); the values of the others come over the cards and carry no gradient, so the gradient is that of
(1-RHO) * sum of the own losses + RHO * m * loss of the mean.
env JOINT=rho, JOINT_N=number of networks (= readers of the ring), FEED_ID=this one, JOINT_PORT (29777), JOINT_W=weights of the networks in the mean (default equal), JOINT_WARM=steps over which rho rises from 0 (2000)."""

import os


class Joint:
    def __init__(self):
        import datetime

        import torch
        import torch.distributed as d

        self.t, self.rho, self.n, self.k, self.s = (
            torch,
            float(os.environ["JOINT"]),
            int(os.environ["JOINT_N"]),
            int(os.environ.get("JOINT_ID", os.environ.get("FEED_ID", "0"))),
            0,
        )
        st = d.TCPStore(
            "127.0.0.1",
            int(os.environ.get("JOINT_PORT", "29777")),
            self.n,
            self.k == 0,
            timeout=datetime.timedelta(minutes=20),
        )
        o = d.ProcessGroupNCCL.Options()
        o._timeout = datetime.timedelta(minutes=20)
        self.pg = d.ProcessGroupNCCL(st, self.k, self.n, o)
        w = os.environ.get("JOINT_W")
        w = [float(x) for x in w.split(",")] if w else [1.0] * self.n
        self.w = [x / sum(w) for x in w]
        self.warm = float(os.environ.get("JOINT_WARM", "2000"))
        self.acc = None
        print(
            f"[joint] network {self.k} of {self.n}, rho {self.rho}, share {self.w[self.k]:.3f}",
            flush=True,
        )

    def loss(
        self, own, q, f
    ):  # own = finished loss of this network, q = its values (with gradient), f(values) = loss of any values on this batch
        t = self.t
        x = q.detach().contiguous()
        out = [t.empty_like(x) for _ in range(self.n)]
        self.pg.allgather([out], [x]).wait()
        m = q * self.w[self.k] + sum(
            o * w for i, (o, w) in enumerate(zip(out, self.w)) if i != self.k
        )
        lm = f(m)
        r = self.rho * min(1.0, (self.s + 1) / max(1.0, self.warm))
        self.s += 1
        with t.no_grad():
            v = t.stack([own.detach().float(), lm.detach().float()])
            self.acc = v if self.acc is None else self.acc * 0.999 + v * 0.001
            if self.s in (1, 100) or self.s % 2000 == 0:
                a = self.acc.tolist()
                print(
                    f"[joint] step {self.s} rho {r:.3f} own {a[0]:.6f} mean {a[1]:.6f}",
                    flush=True,
                )
        return (1 - r) * own + r / self.w[self.k] * lm
