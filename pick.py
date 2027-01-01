#!/usr/bin/env python3
"""pick.py: learn only from the positions that teach something (a round of training should cost less).
Half of the positions of a batch hold .1 to .3 % of the squared slope of the loss (gdist.py): the network already says what their label says. With PICK=.3 a step looks at the values of all positions of the batch (forward pass only),
draws 30 % of them with a probability in proportion to the slope of the loss, p = min(1, c (|slope| + PICK_FLOOR x its mean)), and learns from these with the weight 1/p: the same gradient on average as from the whole batch,
a little more noise (gpick.py), a third of the work.  PICK >= 1 = the whole batch.
Several cards on one stream share the looking: env PICK_N cards (this one = PICK_ID or FEED_ID), every card asks its own network for 1/N of the positions (PICK_M=2: every position is seen by two networks) and tells the others.
PICK_KIND=tree:4,game6:.3 : the loss of these kinds of positions counts that many times, and they are taken that much more readily (another mix of the data without another stream; kinds: tree4 tree6 (search trees with BT4 | BT6 labels),
tree (both), game4 game6 (games with BT4 | BT6 labels), leela (leela96), ltc (long games), tb (tablebase)); shares of the kinds among the positions and the learned ones are printed at steps 0, 500 and every 5,000.
PICK_SAME=1: all cards take the same positions (needed when the networks learn together, joint.py). PICK_PORT port of the group. PICK_EVERY=8 steps between two copies of the first layer that the looking uses.
`python pick.py test START.pt BATCH.npz` compares the gradients on the processor."""

import os, sys

KINDS = (
    "tree4",
    "tree6",
    "game4",
    "game6",
    "leela",
    "ltc",
    "tb",
    "old",
    "n5k",
    "dfrc",
    "multi",
    "t80a",
    "t80b",
    "wrong",
    "mv7",
    "ltc6",
    "tree7",
    "tree8",
)  # from 'old' on: games with BT4 labels by the group of their file (only with the loader of tr_g; elsewhere all are game4)


class Pick:
    def __init__(self):
        import torch, datetime

        E = os.environ.get
        self.t, self.q, self.fl, self.n, self.m = (
            torch,
            float(E("PICK", "1")),
            float(E("PICK_FLOOR", ".2")),
            int(E("PICK_N", "1")),
            int(E("PICK_M", "1")),
        )
        self.k = int(E("PICK_ID", E("FEED_ID", "0")))
        self.every, self.same, self.s, self.mw, self.pg, self.gen, self.sum = (
            int(E("PICK_EVERY", "8")),
            E("PICK_SAME", "0") == "1",
            0,
            None,
            None,
            None,
            None,
        )
        self.fake = int(E("PICK_FAKE", "0"))
        self.kinds = [
            (x.split(":")[0], float(x.split(":")[1]))
            for x in E("PICK_KIND", "").split(",")
            if x
        ]
        assert all(k in KINDS or k == "tree" for k, _ in self.kinds), self.kinds
        if self.n > 1:
            import torch.distributed as d

            st = d.TCPStore(
                "127.0.0.1",
                int(E("PICK_PORT", "29791")),
                self.n,
                self.k == 0,
                timeout=datetime.timedelta(minutes=20),
            )
            o = d.ProcessGroupNCCL.Options()
            o._timeout = datetime.timedelta(minutes=20)
            self.pg = d.ProcessGroupNCCL(st, self.k, self.n, o)
        print(
            f"[pick] {100 * self.q:.0f} % of the positions, floor {self.fl}, card {self.k} of {self.n}, {self.m} networks look at every position, {'the same' if self.same else 'own'} choice",
            flush=True,
        )

    def values(
        self, net, us, them, wi, bi, ls
    ):  # values of the positions without a gradient, plain numbers instead of the rounded ones: good enough for the choice
        from model.modules.feature_transformer.double_ft_functions import (
            double_feature_transform,
        )

        m = getattr(net.model, "_orig_mod", net.model)
        q = m.quantization
        if self.mw is None or self.s % self.every == 0:
            self.mw = m.input.merged_weight_and_bias(False)
        l0 = (
            double_feature_transform(
                us,
                them,
                wi,
                bi,
                self.mw[0].detach(),
                self.mw[1].detach(),
                q.max_ft_activation,
                m.L1,
                "auto",
            )
            * q.l0_correction_factor
        )
        return (
            m.layer_stacks(l0, m.layer_stacks.stack_remap[ls], False, False)
            .float()
            .view(-1)
            * q.nnue2score
        )

    def look(self, net, batch):
        t = self.t
        us, them, wi, bi, _, _, ls = batch
        N = us.shape[0]
        if self.fake > 1:
            L = N // self.fake
            return self.values(net, us[:L], them[:L], wi[:L], bi[:L], ls[:L]).repeat(
                self.fake
            )  # only for measuring the time of a step on one card
        if self.pg is None:
            return self.values(net, us, them, wi, bi, ls)
        L = N // self.n
        assert L * self.n == N
        cut = lambda x, c: x[(c % self.n) * L : (c % self.n) * L + L]
        x = t.cat(
            [
                self.values(net, *(cut(y, self.k + j) for y in (us, them, wi, bi, ls)))
                for j in range(self.m)
            ]
        ).contiguous()
        out = [t.empty_like(x) for _ in range(self.n)]
        self.pg.allgather([out], [x]).wait()
        v = t.zeros(N, device=us.device)
        for c in range(self.n):
            for j in range(self.m):
                cut(v, c + j).add_(out[c][j * L : j * L + L], alpha=1 / self.m)
        return v

    def slope(self, net, v, batch):
        from model.nnue import compute_target_pf_and_outcome, calculate_sf_loss_from_pf

        t = self.t
        oc, sc = batch[4], batch[5]
        lp = net.config.loss_params
        lam = getattr(net, "current_lambda", None)
        lam = 1.0 if lam is None else lam.float().mean()
        with t.no_grad():
            pf, ro, rw = compute_target_pf_and_outcome(sc, oc, lp)
        with t.enable_grad():
            z = v.view_as(sc).detach().requires_grad_(True)
            (g,) = t.autograd.grad(calculate_sf_loss_from_pf(z, pf, ro, lp, lam, rw), z)
        return g.view(-1)

    def kind(
        self, oc
    ):  # number of the kind of every position (KINDS); the loader writes kind of the source x 10 + result into the outcome, result 2 = a position of a search tree (its score is all it has)
        t = self.t
        o = oc.view(-1)
        k = t.floor(o / 10).long()
        tr = (o - 10 * k) > 1.5
        g = k // 8
        k = k % 8
        m = t.tensor([[2, 0], [3, 1], [5, 5], [6, 6], [2, 0], [4, 4]], device=o.device)
        m = m[k.clamp(0, 5), tr.long()]
        m = t.where((m == 1) & (g >= 3), 13 + g.clamp(max=4), m)
        return t.where(
            (m == 3) & (g == 2),
            15,
            t.where(
                ((m == 3) | (m == 1)) & (g == 1),
                14,
                t.where((m == 2) & (g > 0), 6 + g, m),
            ),
        )

    def mix(self, oc):  # factor of every position by its kind, mean 1; and the kinds
        t = self.t
        f = t.ones(len(KINDS), device=oc.device)
        for k, x in self.kinds:
            for j in (
                (0, 1)
                if k == "tree"
                else (2, 7, 8, 9, 10, 11, 12, 13)
                if k == "game4"
                else (KINDS.index(k),)
            ):
                f[j] = x
        kd = self.kind(oc)
        m = f[kd]
        k = getattr(self, "mk", 0)
        x = m.mean()
        self.mm = x if k == 0 else self.mm + (x - self.mm) / min(k + 1, 400)
        self.mk = k + 1
        return m / self.mm.clamp(min=1e-3), kd

    def draw(
        self, g, n, fac=None
    ):  # exactly n positions, chance p = min(1, c s): one point in every step of the running sum
        t = self.t
        s = g.abs()
        s = s + self.fl * s.mean() + 1e-30
        s = s if fac is None else s * fac
        c = n / s.sum()
        for _ in range(10):
            f = c * s >= 1
            c = (n - f.sum()) / (s * ~f).sum().clamp(min=1e-30)
        p = (c * s).clamp(max=1.0).double()
        cs = p.cumsum(0)
        p = p * (n / cs[-1])
        cs = cs * (n / cs[-1])
        if self.gen is None:
            self.gen = t.Generator(device=g.device)
            self.gen.manual_seed(
                20261228 + 1000 * int(os.environ.get("PICK_SEED", "0"))
            )
        i = t.searchsorted(
            cs,
            t.rand(1, generator=self.gen, device=g.device, dtype=t.float64)
            + t.arange(n, device=g.device, dtype=t.float64),
        ).clamp_(max=len(s) - 1)
        return i, (1 / p[i]).float(), p

    def __call__(self, net, batch, step):
        t = self.t
        with t.no_grad():
            N = batch[0].shape[0]
            v = self.look(net, batch)
            if self.q >= 1:
                self.s += 1
                net._pick_w = None
                return batch
        g = self.slope(net, v, batch)
        if self.s % 100 == 0 and not bool(t.isfinite(g).all()):
            print(
                "[pick] step %d: INVALID SLOPE, the training ends" % self.s, flush=True
            )
            os._exit(9)
        with t.no_grad():
            n = max(256, int(self.q * N) // 256 * 256)
            fac = None
            mix = None
            if self.kinds:
                mix, kd = self.mix(batch[4])
                fac = (mix + 1e-6) if fac is None else fac * (mix + 1e-6)
                if self.s in (0, 500, 1000, 2000, 3000) or self.s % 5000 == 0:
                    a = t.bincount(kd, minlength=len(KINDS)).double()
                    b = t.bincount(
                        kd, weights=g.double().abs() * mix, minlength=len(KINDS)
                    )
                    print(
                        "[pick] step %d: share of the positions | of the learning:"
                        % self.s,
                        " ".join(
                            "%s %.1f | %.1f"
                            % (
                                KINDS[j],
                                100 * float(a[j] / a.sum()),
                                100 * float(b[j] / b.sum()),
                            )
                            for j in range(len(KINDS))
                            if float(a[j]) > 0
                        ),
                        flush=True,
                    )
            i, w, p = self.draw(g, n, fac)
            if mix is not None:
                w = w * mix[i]
            if self.same and self.pg is not None:
                b = t.stack([i.double(), w.double()])
                self.pg.broadcast(b, 0).wait()
                i, w = b[0].long(), b[1].float()
            if self.s % 50 == 0:
                x = t.stack(
                    [
                        (g.double() ** 2 / p).sum() / (g.double() ** 2).sum(),
                        w.max().double(),
                        (p > 0.999999).double().mean(),
                    ]
                )
                self.sum = x if self.sum is None else 0.9 * self.sum + 0.1 * x
                if self.s in (0, 500, 1000, 2000, 3000) or self.s % 5000 == 0:
                    print(
                        "[pick] step %d: noise x %.3f, largest weight %.0f, surely taken %.1f %%"
                        % (
                            self.s,
                            *(
                                self.sum
                                * t.tensor(
                                    [1, 1, 100.0], device=g.device, dtype=t.float64
                                )
                            ).tolist(),
                        ),
                        flush=True,
                    )
            self.s += 1
            net._pick_w = w.view(-1, 1)
            net._pick_n = N
            return tuple(x.index_select(0, i) for x in batch)


def test(start, npz):
    import numpy as np, torch

    sys.path.insert(0, ".")
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "16")))
    from model.nnue import NNUE

    net = torch.load(start, map_location="cpu", weights_only=False)
    net.train()
    z = np.load(npz)
    b = [torch.from_numpy(z[k]) for k in ("us", "them", "wi", "bi", "oc", "sc", "ls")]
    net.current_lambda = None
    net._pick_w = None
    from model.nnue import compute_target_pf_and_outcome, calculate_sf_loss_from_pf

    m = net.model
    pr = [(k, p) for k, p in m.named_parameters() if p.requires_grad]

    def grad(bt, w, N):
        for _, p in pr:
            p.grad = None
        v, blk = m(*bt[:4], bt[6], True, True, return_blk_max=True)
        lp = net.config.loss_params
        pf, ro, rw = compute_target_pf_and_outcome(bt[5], bt[4], lp)
        rw = rw if w is None else rw * w
        l = calculate_sf_loss_from_pf(
            v * m.quantization.nnue2score, pf, ro, lp, 1.0, rw
        ) + 2.5e-4 * (blk.mean() if w is None else (blk * w.view(-1)).sum() / N)
        l.backward()
        return float(l), {
            k: p.grad.detach().clone() for k, p in pr if p.grad is not None
        }

    N = b[0].shape[0]
    P = Pick()
    l0, G = grad(b, P.mix(b[4])[0].view(-1, 1) if P.kinds else None, N)
    print(f"whole batch of {N}: loss {l0:.6f}, {len(G)} tensors")
    big = [k for k in G if G[k].numel() > 1e6]
    rel = lambda A, B, K: (
        (
            sum(float(((A[k] - B[k]) ** 2).sum()) for k in K)
            / sum(float((B[k] ** 2).sum()) for k in K)
        )
        ** 0.5
    )
    small = [k for k in G if k not in big]
    S = None
    R = int(os.environ.get("ROUNDS", "12"))
    e = []
    for r in range(R):
        x = P(net, tuple(b), r)
        l, g = grad(x, net._pick_w, N)
        e.append((rel(g, G, big), rel(g, G, small), l))
        S = g if S is None else {k: S[k] + g[k] for k in S}
    M = {k: v / R for k, v in S.items()}
    a = np.array(e)
    print(
        f"{x[0].shape[0]} positions drawn, {R} times: distance to the gradient of the whole batch, first layer {a[:, 0].mean():.3f}, other layers {a[:, 1].mean():.3f}; of the mean of all {R}: {rel(M, G, big):.3f}, {rel(M, G, small):.3f} (1/sqrt({R}) = {R**-0.5:.3f} of the above when it is unbiased); loss {a[:, 2].mean():.6f} +- {a[:, 2].std() / R**0.5:.6f}"
    )
    # a plain random share of the same size, for comparison
    n = x[0].shape[0]
    e = []
    for r in range(4):
        i = torch.randperm(N)[:n]
        l, g = grad([y[i] for y in b], None, n)
        e.append((rel(g, G, big), rel(g, G, small)))
    a = np.array(e)
    print(
        f"the same number of positions without a choice: {a[:, 0].mean():.3f}, {a[:, 1].mean():.3f}"
    )


if __name__ == "__main__":
    {"test": test}[sys.argv[1]](*sys.argv[2:])
