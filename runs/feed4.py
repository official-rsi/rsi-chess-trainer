#!/usr/bin/env python3
"""feed4.py RING CONSUMERS WORKERS OPTS LIST [BATCHES] [option=value ..]      one stream of training batches for several trainings at once
Runs in a trainer's folder. Opens the trainer's own C++ loader ONCE and lays every finished batch into a ring in shared memory; every training reads the same batches in the same order (feedpatch.py),
so the processors decode each position once and not once a card. RING = file in /dev/shm; OPTS = option file of the stage (the filters are taken from it); LIST = data files, one per line.
Ring: page 0 = int64 words [magic, slots, slot bytes, batch size, wanted batches, produced, stop, consumers, .. 64: readers' progress]; slot = 4096 bytes head (int64 seq, size, white, black, max active, inputs) + floats + packed.
reload=SECONDS (30): when LIST changes, a second loader with the new files is opened, filled for 20 s and takes over; the readers notice nothing. 0 = never.
balance_window_mb=100000: the loader picks the file that is furthest below its share of the last WINDOW bytes. The trainer's 400 MB are meant for some fifty large files; with thousands of
pieces the smaller pieces are never read (2,891 of 7,660, search trees 4.0 instead of 13.3 % of the reading; mixsim.py). The line "mix" says what has really been read.
pctable=FILE pcalpha=X: mix of men from a table of 33 weights, X = part of the game positions that passes that filter (pctable.py, mixtest.py).
mixing=K (32): K batches of the loader are cut into K parts each, and every batch in the ring gets one part of each.  The loader's own batches hold a few pieces each (up to 78 % of one kind of data): the gradient of the small layers scattered
10 times as much as with mixed batches (mixnoise.py).  Nothing is copied more often than before.  mixing=1 = as feed3.py.  check=1 compares the first group row by row.
rooks=1: the cases of the small layers are counted with the further key 'rooks' (384 instead of 192); readers whose network does not know it drop the last bit (feedpatch.py)."""

import sys, os, time, threading, ctypes, mmap
import numpy as np, resource

resource.setrlimit(
    resource.RLIMIT_NOFILE,
    (min(500000, resource.getrlimit(resource.RLIMIT_NOFILE)[1]),)
    + resource.getrlimit(resource.RLIMIT_NOFILE)[1:],
)  # one open file a piece, twice while a new list comes in
sys.path.insert(0, ".")
from data_loader import stream
from data_loader.config import (
    DataloaderSkipConfig,
    DataloaderIOConfig,
    DataloaderDDPConfig,
    DataloaderHllConfig,
)
from data_loader._native import c_lib
import dataclasses

ring, consumers, workers, optf, listf = (
    sys.argv[1],
    int(sys.argv[2]),
    int(sys.argv[3]),
    sys.argv[4],
    sys.argv[5],
)
rest = sys.argv[6:]
want = int(rest[0]) if rest and "=" not in rest[0] else 0
ov = dict(a.split("=", 1) for a in rest if "=" in a)
for k, v in (
    ("pctable", "PC_TABLE"),
    ("pcalpha", "PC_ALPHA"),
):  # the wanted mix of men from a table (pctable.py: needs the trainer copy tr_m3); read by the loader when a stream is opened
    if k in ov:
        os.environ[v] = ov[k]
if "pctable" in ov:
    assert (
        len(open(ov["pctable"]).read().split()) == 33
        and "pcalpha" in ov
        and "PC_TABLE" in open("data_loader/cpp/training_data_loader.cpp").read()
    ), "this trainer has no loader with a table"
opt = {}
for l in open(optf):
    l = l.strip()
    if l.startswith("--"):
        k, _, v = l[2:].partition("=")
        v = v if _ else True
        if k.startswith("no-") and v is True:
            k, v = k[3:], False
        opt[k.replace("-", "_")] = v
opt.update({k.replace("-", "_"): v for k, v in ov.items()})
kw = {}
for f in dataclasses.fields(DataloaderSkipConfig):
    if f.name in opt:
        v = opt[f.name]
        t = type(f.default)
        kw[f.name] = (
            (v in (True, "True", "true", "1"))
            if t is bool
            else t(float(v))
            if t is int
            else float(v)
        )
cfg = DataloaderSkipConfig(**kw)
files = [l.strip() for l in open(listf) if l.strip()]
B = int(opt["batch_size"])
feat = opt["features"].replace("^", "")
keys = opt["ls_keys"] + (
    ":rooks" if "rooks" in ov and not opt["ls_keys"].endswith("rooks") else ""
)
io = DataloaderIOConfig(
    balance_window_mb=int(opt.get("balance_window_mb", 100000)),
    shuffle_buffer_entries=int(opt.get("shuffle_buffer_entries", 1048576)),
)
print(time.strftime("%T"), "filters", kw, flush=True)
print(
    time.strftime("%T"),
    len(files),
    "files,",
    B,
    "positions a batch,",
    workers,
    "threads,",
    consumers,
    "readers, shuffle",
    io.shuffle_buffer_entries,
    flush=True,
)
SL = int(ov.get("slots", 24))
FL = 3 * 4 * B
PK = 4 * (3 * B + 2 + 2 * B * int(ov.get("active", 160)))
SB = ((4096 + FL + PK + 4095) // 4096) * 4096
HEAD = 4096
ATT = (
    "attach" in ov
)  # attach=1: a new feeder for a ring whose feeder has died; it goes on with the first batch that is missing
fd = os.open(ring, os.O_RDWR | (0 if ATT else os.O_CREAT | os.O_TRUNC), 0o600)
if not ATT:
    os.ftruncate(fd, HEAD + SL * SB)
mm = mmap.mmap(fd, HEAD + SL * SB)
mem = np.frombuffer(mm, dtype=np.uint8)
base = mem.ctypes.data
H = mem[:HEAD].view(np.int64)
if ATT:
    assert (H[0], H[1], H[2], H[3], H[7]) == (20261227, SL, SB, B, consumers), (
        "another ring"
    )
    want = int(H[4])
else:
    H[:] = 0
    for i in range(SL):
        mem[HEAD + i * SB : HEAD + i * SB + 64].view(np.int64)[0] = -1
if not ATT:
    H[1], H[2], H[3], H[4], H[7], H[8] = (
        SL,
        SB,
        B,
        want,
        consumers,
        int(keys.endswith(":rooks")),
    )
    H[64 : 64 + consumers] = 0
    H[0] = 20261227
H[6] = 0


def opened(f):
    return stream.create_sparse_batch_stream(
        feat.encode(),
        workers,
        f,
        B,
        True,
        cfg,
        DataloaderDDPConfig(rank=0, world_size=1),
        DataloaderHllConfig(),
        io,
        ls_keys=keys,
    )


def kind(p):
    p = os.path.basename(p).lower()
    return next(
        (
            k
            for k, w in (
                ("trees", "searchtree"),
                ("LTC", "ltc-2026"),
                ("leela96", "leela96"),
                ("BT6", "relabel-bt6"),
                ("wrong", "wrongisright"),
                ("nodes5000", "nodes5000pv2"),
                ("dfrc", "dfrc"),
                ("multinet", "multinet"),
                ("table", "dtm"),
            )
            if w in p
        ),
        "other",
    )


def mix(
    h, f
):  # what has been read against what is there, in % by kind, and the pieces never read
    a, b, never = {}, {}, 0
    for x, st in zip(f, stream.get_io_stats(h)):
        k = kind(x)
        a[k] = a.get(k, 0) + st["bytes_read"]
        b[k] = b.get(k, 0) + os.path.getsize(x)
        never += st["chunks_read"] == 0
    u, v = max(1, sum(a.values())), max(1, sum(b.values()))
    return (
        " ".join(
            f"{k} {100 * a[k] / u:.1f}/{100 * b[k] / v:.1f}"
            for k in sorted(b, key=lambda k: -b[k])
        )
        + f"; {u / 1e9:.0f} GB read, {never} of {len(f)} pieces not yet"
    )


names = [files]
cur = [opened(files)]
busy = {}
before = [0, 0, 0]
lock = threading.Lock()
ticket = [int(H[64 : 64 + consumers].min()) if ATT else 0]
there = lambda s: (
    ATT
    and int(mem[HEAD + (s % SL) * SB : HEAD + (s % SL) * SB + 64].view(np.int64)[0])
    == s
)
T = int(ov.get("copiers", 4))
biggest = [0]
waited = [0.0, 0.0]
MIX = int(ov.get("mixing", 32))
assert B % MIX == 0
F = int(ov.get("fetchers", 3))
pool, groups = [], []
have = threading.Condition(lock)
CHECK = "check" in ov


def fetch():
    while not H[6]:
        me = threading.get_ident()
        with have:
            while len(pool) + sum(g["left"] for g in groups) > 3 * MIX and not H[6]:
                have.wait(0.05)
            h = cur[0]
            busy[me] = h
        t0 = time.perf_counter()
        b = stream.fetch_next_sparse_batch(h)
        t1 = time.perf_counter()
        with have:
            busy[me] = None
        if not b:
            print("the stream is empty", flush=True)
            H[6] = 1
            return
        c = b.contents
        assert c.size == B
        nw, nb = c.num_active_white_features, c.num_active_black_features
        f = np.ctypeslib.as_array(c.is_white, (3 * B,)).reshape(3, B)
        k = np.ctypeslib.as_array(c.packed, (3 * B + 2 + nw + nb,))
        x = dict(
            b=b,
            f=f,
            a=k[: B + 1],
            c=k[B + 1 : 2 * B + 2],
            rw=k[2 * B + 2 : 2 * B + 2 + nw],
            rb=k[2 * B + 2 + nw : 2 * B + 2 + nw + nb],
            ls=k[2 * B + 2 + nw + nb :],
            m=c.max_active_features,
            i=c.num_inputs,
        )
        with have:
            pool.append(x)
            waited[0] += t1 - t0
            if len(pool) >= MIX:
                groups.append(dict(raw=pool[:MIX], s0=ticket[0], next=0, left=MIX))
                del pool[:MIX]
                ticket[0] += MIX
                have.notify_all()


def write(raw, j, off):
    c = B // MIX
    i, e = j * c, (j + 1) * c
    NW = sum(int(p["a"][e] - p["a"][i]) for p in raw)
    NB = sum(int(p["c"][e] - p["c"][i]) for p in raw)
    n = 4 * (3 * B + 2 + NW + NB)
    assert n <= PK, (n, PK)
    D = mem[off + 4096 : off + 4096 + 12 * B].view(np.float32).reshape(3, B)
    K = mem[off + 4096 + FL : off + 4096 + FL + n].view(np.int32)
    a, b, rw, rb, ls = (
        K[: B + 1],
        K[B + 1 : 2 * B + 2],
        K[2 * B + 2 : 2 * B + 2 + NW],
        K[2 * B + 2 + NW : 2 * B + 2 + NW + NB],
        K[2 * B + 2 + NW + NB :],
    )
    a[0] = b[0] = 0
    x = y = 0
    for q, p in enumerate(raw):
        o = q * c
        u0, u1, v0, v1 = int(p["a"][i]), int(p["a"][e]), int(p["c"][i]), int(p["c"][e])
        D[:, o : o + c] = p["f"][:, i:e]
        ls[o : o + c] = p["ls"][i:e]
        np.add(
            p["a"][i + 1 : e + 1], x - u0, out=a[o + 1 : o + c + 1], casting="unsafe"
        )
        np.add(
            p["c"][i + 1 : e + 1], y - v0, out=b[o + 1 : o + c + 1], casting="unsafe"
        )
        rw[x : x + u1 - u0] = p["rw"][u0:u1]
        rb[y : y + v1 - v0] = p["rb"][v0:v1]
        x += u1 - u0
        y += v1 - v0
    if CHECK:
        for r in np.random.default_rng(j).integers(0, B, 400):
            p = raw[r // c]
            z = i + r % c
            assert (
                (D[:, r] == p["f"][:, z]).all()
                and ls[r] == p["ls"][z]
                and (rw[a[r] : a[r + 1]] == p["rw"][p["a"][z] : p["a"][z + 1]]).all()
                and (rb[b[r] : b[r + 1]] == p["rb"][p["c"][z] : p["c"][z + 1]]).all()
                and a[r + 1] - a[r] == p["a"][z + 1] - p["a"][z]
            ), (j, r)
        print("part", j, "of a group: 400 rows equal to their source", flush=True)
    return NW, NB, max(p["m"] for p in raw), raw[0]["i"], n


def run():
    while not H[6]:
        with have:
            g = next((g for g in groups if g["next"] < MIX), None)
            if g is None:
                have.wait(0.05)
                continue
            j = g["next"]
            g["next"] += 1
        s = g["s0"] + j
        off = HEAD + (s % SL) * SB
        t2 = time.perf_counter()
        while int(H[64 : 64 + consumers].min()) <= s - SL and not H[6]:
            time.sleep(0.0005)
        if H[6]:
            return
        t3 = time.perf_counter()
        n = 0
        if not want or s < want:
            w = mem[off : off + 64].view(np.int64)
            w[0] = -1
            NW, NB, mx, inp, n = write(g["raw"], j, off)
            w[1], w[2], w[3], w[4], w[5] = B, NW, NB, mx, inp
            w[0] = s
        with have:
            g["left"] -= 1
            waited[1] += t3 - t2
            if n:
                H[5] = max(H[5], s + 1)
                biggest[0] = max(biggest[0], n)
            done = g["left"] == 0
            if done:
                groups.remove(g)
            have.notify_all()
        if done:
            for p in g["raw"]:
                stream.destroy_sparse_batch(p["b"])
        if want and s >= want:
            return


def reload():
    m = open(listf).read()
    while not H[6]:
        time.sleep(float(ov.get("reload", 30)))
        n = open(listf).read()
        if n == m or not n.strip():
            continue
        m = n
        f = [l.strip() for l in n.splitlines() if l.strip()]
        g = [x for x in f if os.path.exists(x)]
        try:
            new = opened(g)
        except Exception as e:
            print(
                time.strftime("%T"),
                "the new list failed, the old one goes on:",
                repr(e)[:200],
                flush=True,
            )
            continue
        time.sleep(20)
        with lock:
            old = cur[0]
            cur[0] = new
            names[0] = g
        while True:
            with lock:
                still = any(x is old for x in busy.values())
            if not still:
                break
            time.sleep(0.05)
        q = stream.get_unique_position_stats(old)
        for i in range(3):
            before[i] += q[i]
        stream.destroy_sparse_batch_stream(old)
        print(
            time.strftime("%T"),
            f"new list from batch {int(H[5])} on: {len(g)} files, {sum(os.path.getsize(x) for x in set(g)) / 1e9:.1f} GB",
            flush=True,
        )


if float(ov.get("reload", 30)):
    threading.Thread(target=reload, daemon=True).start()
ts = [threading.Thread(target=run, daemon=True) for _ in range(T)]
[t.start() for t in ts]
[threading.Thread(target=fetch, daemon=True).start() for _ in range(F)]
last = (time.time(), int(H[5]))
start = time.time()
said = 0
while any(t.is_alive() for t in ts):
    time.sleep(1)
    if time.time() - last[0] >= float(ov.get("every", 60)) or (
        want and H[5] >= want and last[1] < want
    ):
        now, p = time.time(), int(H[5])
        r = (p - last[1]) / (now - last[0])
        last = (now, p)
        with lock:
            q = stream.get_unique_position_stats(cur[0])
        pre, tot, uniq = [a + b for a, b in zip(before, q)]
        print(
            time.strftime("%T"),
            f"batch {p}{'/%d' % want if want else ''}: {r:.1f} a second = {r * B / 1e6:.2f} million positions; read {pre / 1e9:.2f} billion, used {tot / 1e9:.3f}, different {uniq / 1e9:.3f}; waits for the loader {waited[0]:.0f} s, for the readers {waited[1]:.0f} s; block {biggest[0] / 1e6:.0f} of {PK / 1e6:.0f} MB; readers {[int(x) for x in H[64 : 64 + consumers]]}",
            flush=True,
        )
        said += 1
        if said in (1, 3) or said % 10 == 0:
            with lock:
                print(
                    time.strftime("%T"),
                    "mix read/there:",
                    mix(cur[0], names[0]),
                    flush=True,
                )
while want and int(H[64 : 64 + consumers].min()) < want and not H[6]:
    time.sleep(1)
print(
    time.strftime("%T"),
    "done",
    int(H[5]),
    "batches in",
    int(time.time() - start),
    "s",
    flush=True,
)
os._exit(0)
