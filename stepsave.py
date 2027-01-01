"""stepsave.py: saves the state of a training every STEPSAVE steps into STEPDIR (env), the newest two are kept; so a long run can go on after a fault (run.py). After a restart the pull towards the start values (--anchor-wd)
is set up again with the values of the first start file (env ANCHOR_PT); the trainer itself would forget it."""

import glob
import os
import re


def save(tr):
    d = os.environ["STEPDIR"]
    os.makedirs(d, exist_ok=True)
    tr.save_checkpoint(f"{d}/step{tr.global_step}.ckpt")
    f = sorted(
        glob.glob(d + "/step*.ckpt"), key=lambda x: int(re.search(r"step(\d+)", x)[1])
    )
    for x in f[:-2]:
        os.remove(x)
    print(f"[stepsave] step {tr.global_step}", flush=True)


def start_values(
    model, step
):  # {id of a parameter: its value in the first start file}; empty at step 0, where the parameters still have these values
    if not step:
        return {}
    import torch

    m = torch.load(
        os.environ["ANCHOR_PT"], weights_only=False, map_location="cpu"
    ).model
    a = {k.replace("_orig_mod.", ""): v for k, v in m.named_parameters()}
    r = {}
    for k, p in model.named_parameters():
        v = a[k.replace("_orig_mod.", "")]
        assert v.shape == p.shape, (k, v.shape, p.shape)
        r[id(p)] = v.detach().to(p.device, p.dtype)
    print(
        f"[stepsave] the pull towards {os.environ['ANCHOR_PT']} is set up again at step {step}",
        flush=True,
    )
    return r
