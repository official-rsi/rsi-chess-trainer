#!/usr/bin/env python3
"""For a server with two halves: several plans can run side by side, each on its own cards; new lines of a plan:
  card0 N = the first card of this plan | cpus A;B;.. = processors of each training | feedcpu LIST = processors of the stream (the ring then lies in the memory of that half) | feednice N (default 10)
The line  pick N [same]; several lines  joint RHO 0,1,2,3  = several teams on one stream, each learns together for itself (and with  pick team same  each team draws its own positions together)
run.py PLAN ..      several trainings at once on one shared stream, one plan after the other; goes on by itself after a fault.   PLAN = text file:
  tag NAME | steps N | list FILE | feed STAGE (option file whose filters the stream takes) | workers N | joint RHO [0,1,2,3] (these lines, default all, learn together) | env X=Y | feedopts .. | save STEPS (state every so many steps, default 16384)
  net START STAGE [more options, env:X=Y for this network alone]     one line a card, in order; START = /root/nets/START.pt; STAGE = option file c4 | frozen | long ..
  team NAME=0,1,2,3[:shares]           judged at the end by team.py (numbers of the lines), against version 12's four; the text goes to /root/log/judge_TAG.txt
At the end every line gives a finished network with its judge values (/root/nets/out/list.tsv) and a start file /root/nets/TAG_i.pt for a next stage.  Faults: a training that ends with an error, a ring that stands still for 5 minutes:
all are ended and started again from the newest state that all of them have; a feeder that dies is replaced at once."""

import glob, os, re, signal, subprocess, sys, time, zlib
from concurrent.futures import ThreadPoolExecutor

LOG = "/root/log/multi.log"


def say(*a):
    t = time.strftime("%T", time.gmtime()) + " " + " ".join(map(str, a))
    print(t, flush=True)
    open(LOG, "a").write(t + "\n")


def cases(s):
    p = f"/root/nets/{s}.cases"
    return open(p).read().strip() if os.path.exists(p) else "192"


def sets(s):
    p = f"/root/nets/{s}.sets"
    return (
        dict(l.split("=", 1) for l in open(p).read().split())
        if os.path.exists(p)
        else {}
    )  # a start file with two sets of networks or more cells (sets.py): what its training needs


def setopts(s):
    e = sets(s)
    k = "piececount:queen:pawnhalf:manyoffi" + (":rooks" if cases(s) == "384" else "")
    if not e:
        return []
    return [
        "--features="
        + (
            "Full_ThreatsS+PP_3WideS+K32H3S^"
            if e["SETS"] == "2"
            else "Full_Threats+PP_3Wide+K32H3S^"
        ),
        "--ls-keys=" + k + (":sets" if e["SETS"] == "2" else ""),
        "--ls-factors=" + k.replace("piececount:queen", "piececount+queen"),
    ]


CPU = [
    "0-4,64-68",
    "5-9,69-73",
    "10-14,74-78",
    "16-20,80-84",
    "32-36,96-100",
    "37-41,101-105",
    "42-46,106-110",
    "48-52,112-116",
]


def end(ps):
    for p in ps:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    for p in ps:
        p.wait()


def own(
    T,
):  # ends what is left of THIS run and of nothing else and of no other training on the machine
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                a = (
                    open(f"/proc/{d}/cmdline", "rb")
                    .read()
                    .decode(errors="replace")
                    .split("\0")
                )
            except OSError:
                continue
            if any(
                x.startswith(f"--default_root_dir=/root/runs/{T}_")
                and x[len(f"--default_root_dir=/root/runs/{T}_") :].isdigit()
                for x in a
            ):
                os.kill(int(d), signal.SIGKILL)


def head(ring):
    import numpy as np

    try:
        return np.fromfile(ring, dtype=np.int64, count=80)
    except (FileNotFoundError, ValueError):
        return None


def run(plan):
    L = [l.split("#")[0].strip() for l in open(plan)]
    g = lambda k, d="": next(
        (l.split(None, 1)[1] for l in L if l.split(None, 1)[:1] == [k] and " " in l), d
    )
    many = lambda k: [l.split(None, 1)[1] for l in L if l.startswith(k + " ")]
    T, N, lst, feed, W = (
        g("tag"),
        int(g("steps")),
        g("list"),
        g("feed"),
        g("workers", "100"),
    )
    nets = [x.split() for x in many("net")]
    n = len(nets)
    JJ = [x.split() for x in many("joint")]
    TM = [
        (x[0], [int(y) for y in x[1].split(",")] if len(x) > 1 else list(range(n)))
        for x in JJ
    ]
    J = JJ
    SAVE = int(g("save", "16384"))
    opts = f"/root/tools/opts/{feed}.opts"
    B = int(re.search(r"^--batch-size=(\d+)", open(opts).read(), re.M)[1])
    ring = f"/dev/shm/ring_{T}"
    RK = ["rooks=1"] if any(cases(x[0]) == "384" for x in nets) else []
    TR = "/root/w/" + os.environ.get("TRAINER", "tr_rooks")
    RAW = int(
        g("raw", "1")
    )  # plan line  raw K: a step takes K batches of the stream (lean_engine.py, trainer tr_j); 'steps' stays the number of batches of the stream
    env0 = dict(
        os.environ, PICK_RAW=str(RAW), **dict(x.split("=", 1) for x in many("env"))
    )
    say(f"{T}: {n} networks, {N} steps, joint {J or 'no'}")

    def feeder(steps, *more):
        return subprocess.Popen(
            [
                *(["taskset", "-c", g("feedcpu")] if g("feedcpu") else []),
                "nice",
                "-n",
                g("feednice", "10"),
                "/root/venv/bin/python",
                "-u",
                os.environ.get("FEEDER", "/root/tools/feed.py"),
                ring,
                str(n),
                W,
                opts,
                lst,
                str(steps),
                *RK,
                *g("feedopts").split(),
                *more,
            ],
            cwd=TR,
            stdout=open(f"/root/log/feed_{T}.log", "a"),
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    for attempt in range(30):
        have = [
            {
                int(re.search(r"step(\d+)", f)[1])
                for f in glob.glob(f"/root/runs/{T}_{i}/steps/step*.ckpt")
            }
            for i in range(n)
        ]
        both = set.intersection(*have)
        s = max(both) if both else 0
        if os.path.exists(ring):
            os.remove(ring)
        fd = feeder(N - s * RAW)
        ps = []
        say(f"{T}: start {attempt + 1} from step {s}")
        for i, x in enumerate(nets):
            st = f"/root/nets/{x[0]}.pt"
            if s:
                st = f"/root/runs/{T}_{i}/steps/step{s}.ckpt"
                for k in ("table", "cases"):
                    subprocess.run(["cp", f"/root/nets/{x[0]}.{k}", f"{st}.{k}"])
            e = dict(
                env0,
                FEED=ring,
                FEED_ID=str(i),
                W="4",
                DIR=f"/root/runs/{T}_{i}",
                RUN_STEPS=str(N // RAW),
                TR=os.path.basename(TR),
                STEPSAVE=str(SAVE),
                STEPDIR=f"/root/runs/{T}_{i}/steps",
                ANCHOR_PT=f"/root/nets/{x[0]}.pt",
            )
            more = setopts(x[0]) + [t for t in x[2:] if not t.startswith("env:")]
            e.update(sets(x[0]))
            J, team, tn = next(
                ((a, b, c) for c, (a, b) in enumerate(TM) if i in b), ("", [], 0)
            )
            if J:
                e.update(
                    JOINT=J,
                    JOINT_N=str(len(team)),
                    JOINT_ID=str(team.index(i)),
                    JOINT_PORT=str(
                        20000 + (zlib.crc32(T.encode()) + attempt + 40 * tn) % 9000
                    ),
                )
                more = more + ["--data-loader-threads=1"]
                if s:
                    e["JOINT_WARM"] = "1"
            if g(
                "pick"
            ):  # plan line  pick N [same]: the N cards (or  pick team [same]: the cards of a team) look at the positions together (pick.py); PICK=share comes with env or env: of a line
                w = g("pick").split()
                tm = w[0] == "team"
                e.update(
                    PICK_N=str(len(team)) if tm else w[0],
                    PICK_ID=str(team.index(i) if tm else i),
                    PICK_SAME=str(int("same" in w)),
                    PICK_PORT=str(
                        29100
                        + (zlib.crc32(T.encode()) + attempt + (40 * tn if tm else 0))
                        % 400
                    ),
                    PICK_SEED=str(s + 1000003 * (tn if tm else 0)),
                )
                more = more + (
                    ["--data-loader-threads=1"]
                    if "--data-loader-threads=1" not in more
                    else []
                )
            e.update(
                t[4:].split("=", 1) for t in x[2:] if t.startswith("env:")
            )  # settings of one network alone, e.g. env:JOINT=0 (its own loss only; the others still count its value in the mean)
            ps.append(
                subprocess.Popen(
                    [
                        "/root/tools/stage.sh",
                        f"{T}_{i}",
                        str(i + int(g("card0", "0"))),
                        (g("cpus").split(";") if g("cpus") else CPU)[i],
                        x[1],
                        "1",
                        st,
                        lst,
                        f"--epoch-size={(N - s * RAW) * B}",
                        "--validation-size=0",
                        f"--one-cycle-steps={N // RAW}",
                        f"--lambda-schedule-steps={N // RAW}",
                        *more,
                    ],
                    env=e,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            )
        t0 = last = time.time()
        done = -1
        bad = ""
        while True:
            time.sleep(2)
            rc = [p.poll() for p in ps]
            H = head(ring)
            now = time.time()
            if any(r for r in rc):
                bad = "exits " + str(rc)
                break
            if all(r == 0 for r in rc):
                break
            if H is not None and int(H[64 : 64 + n].min()) != done:
                done = int(H[64 : 64 + n].min())
                last = now
            if fd.poll() is not None and H is not None and int(H[5]) < N - s * RAW:
                say(
                    f"{T}: the feeder ended ({fd.returncode}) at batch {int(H[5])}, a new one"
                )
                fd = feeder(N - s * RAW, "attach=1")
                time.sleep(20)
            if now - last > (900 if done <= 0 else 300):
                bad = f"stands still at batch {done}"
                break
        end([p for p in ps if p.poll() is None] + ([fd] if fd.poll() is None else []))
        if not bad:
            break
        say(f"{T}: FAULT {bad}, all are ended")
        own(T)
        time.sleep(5)
    else:
        say(f"{T}: given up after 30 starts")
        return False
    say(f"{T}: trainings ended")

    def fin2(i):  # a training with two sets of networks: two files; gives KEY0/KEY1
        r = subprocess.run(
            [
                "bash",
                "/root/tools/out_sets.sh",
                f"/root/runs/{T}_{i}",
                f"{T}_{i}",
                nets[i][0],
            ],
            env=dict(os.environ, T=str(max(8, 112 // len(nets)))),
            capture_output=True,
            text=True,
        )
        m = re.findall(r"set ([01]) nn-([0-9a-f]{12}) \d+ bytes", r.stdout)
        say(r.stdout.strip().replace("\n", " | ")[-600:] or r.stderr[-600:])
        return "/".join(k for _, k in sorted(m)) if len(m) == 2 else None

    def fin(
        i,
    ):  # all side by side: a minute and a half instead of four (the cards wait meanwhile)
        r = subprocess.run(
            ["bash", "/root/tools/out.sh", f"/root/runs/{T}_{i}", f"{T}_{i}"],
            env=dict(
                os.environ,
                TAB=f"/root/nets/{nets[i][0]}.table",
                T=str(max(8, 112 // len(nets))),
                **{
                    "TIE_MAP": t[12:]
                    for t in nets[i][2:]
                    if t.startswith("env:TIE_MAP=")
                },
            ),
            capture_output=True,
            text=True,
        )
        m = re.search(r"nn-([0-9a-f]{12}) \d+ bytes", r.stdout)
        say(r.stdout.strip().replace("\n", " | ")[-300:] or r.stderr[-300:])
        return m[1] if m else None

    with ThreadPoolExecutor(len(nets)) as ex:
        out = list(
            ex.map(
                lambda i: fin2(i) if sets(nets[i][0]).get("SETS") == "2" else fin(i),
                range(len(nets)),
            )
        )
    if os.path.exists(ring):
        os.remove(ring)
    if any(
        o and "/" in o for o in out
    ):  # judged by the two sorts of searches they are made for; plan lines: ref KEY0 [KEY1] | also NAME=KEY0/KEY1,..
        ref = (g("ref", "b0bb659395d6").split() * 2)[:2]
        q = (
            many("also")
            + [f"{T}_{i}={o}" for i, o in enumerate(out) if o]
            + [
                t.split("=")[0]
                + "="
                + ",".join(out[int(k)] for k in t.split("=")[1].split(","))
                for t in many("team")
                if all(out[int(k)] for k in t.split("=")[1].split(","))
            ]
        )
        o = ""
        for wt in ("", "c4"):
            r = subprocess.run(
                ["/root/venv/bin/python", "/root/tools/sets_judge.py", *ref, *q],
                cwd="/root/fz",
                env=dict(os.environ, WT=wt),
                capture_output=True,
                text=True,
            )
            o += (
                f"weights {wt or 'that forecast games'}\n"
                + r.stdout
                + r.stderr[-1500:]
                + "\n"
            )
        open(f"/root/log/judge_{T}.txt", "w").write(o)
        say(f"{T}: ready, judge_{T}.txt")
        return True
    q = [
        f"{t.split('=')[0]}={','.join(out[int(k)] for k in t.split('=')[1].split(':')[0].split(','))}"
        + (":" + t.split(":")[1] if ":" in t else "")
        for t in many("team")
    ]
    r = subprocess.run(
        [
            "/root/venv/bin/python",
            "/root/tools/team.py",
            "v12=A_36f9,A_c4ea,A_916e,A_a5d9",
            *q,
        ],
        capture_output=True,
        text=True,
    )
    open(f"/root/log/judge_{T}.txt", "w").write(r.stdout + r.stderr[-2000:])
    say(f"{T}: ready, judge_{T}.txt")
    return True


if __name__ == "__main__":
    for p in sys.argv[1:]:
        if not run(p):
            sys.exit(1)
