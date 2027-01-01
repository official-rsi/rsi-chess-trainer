#!/usr/bin/env python3
"""average.py OUTDIR KEY=K[:w],K[:w],.. ..      one network whose weights are the mean of the weights of several (all trained from the same start, same table of cases); K = first digits of the hash
writes OUTDIR/nn-KEY.nnue (KEY = 12 characters, made up by the caller, no hash); names of the tables are not changed"""

import sys, os, glob, numpy as np

D = ["/root/nets/out/", "/root/nets/"]
find = lambda k: next(f for d in D for f in sorted(glob.glob(f"{d}nn-{k}*.nnue")))
out = sys.argv[1]
os.makedirs(out, exist_ok=True)
NR = 131952


def parts(b):
    n = int(b[8:12].view(np.uint32)[0])
    a = 12 + n
    r, s = (int(x) for x in b[a + 4 : a + 12].view(np.uint32))
    f = a + 12 + 2 * r  # description, table: hash, raw cases, stored stacks, table
    bi = f + 4
    w = bi + 2048
    st = w + NR * 1024
    assert (
        len(b) - st == s * 35208
        or len(b) - st - 4 == s * 35208
        or (len(b) - st) % 35208 < 64
    ), (len(b) - st, s)
    return bi, w, st, s


for q in sys.argv[2:]:
    key, ks = q.split("=")
    ks = [
        (x.split(":")[0], float(x.split(":")[1]) if ":" in x else 1.0)
        for x in ks.split(",")
    ]
    W = sum(w for _, w in ks)
    B = [np.fromfile(find(k), dtype=np.uint8) for k, _ in ks]
    bi, w0, st, s = parts(B[0])
    o = B[0].copy()
    for b in B[1:]:
        assert (
            len(b) == len(o)
            and parts(b) == (bi, w0, st, s)
            and (b[96 : bi - 4] == o[96 : bi - 4]).all()
        ), "other shape"
    mean = lambda t, lo, n: sum(
        (w / W)
        * b[lo : lo + n * t().itemsize]
        .view(t)
        .astype(np.float32 if t is np.int8 else np.float64)
        for (_, w), b in zip(ks, B)
    )
    o[bi:w0] = np.rint(mean(np.int16, bi, 1024)).astype(np.int16).view(np.uint8)
    for c in range(0, NR, 16384):
        n = min(16384, NR - c) * 1024
        o[w0 + c * 1024 : w0 + c * 1024 + n] = (
            np.rint(mean(np.int8, w0 + c * 1024, n)).astype(np.int8).view(np.uint8)
        )
    for i in range(s):
        p = st + i * 35208 + 4
        for t, n in (
            (np.int32, 32),
            (np.int8, 32768),
            (np.int32, 32),
            (np.int8, 2048),
            (np.int32, 1),
            (np.int8, 128),
        ):
            z = n * t().itemsize
            o[p : p + z] = np.rint(mean(t, p, n)).astype(t).view(np.uint8)
            p += z
    f = f"{out}/nn-{key}.nnue"
    o.tofile(f)
    d = [
        np.sqrt(
            np.mean(
                (
                    b[w0 : w0 + 20000 * 1024].view(np.int8).astype(np.float32)
                    - o[w0 : w0 + 20000 * 1024].view(np.int8)
                )
                ** 2
            )
        )
        for b in B
    ]
    print(
        f,
        len(o),
        "rms distance of the members (first 20,000 rows):",
        " ".join("%.3f" % x for x in d),
    )
