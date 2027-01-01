"""One stream of training batches for several trainings on this machine (data_loader/shared_stream.py).

Takes the data, filters, features and batch size from the same options as train.py:

    python serve_batches.py --shared-stream /dev/shm/batches --readers 2 --num-workers 32 A.binpack B.binpack &
    CUDA_VISIBLE_DEVICES=0 python train.py --shared-stream /dev/shm/batches --shared-stream-reader 0 ... &
    CUDA_VISIBLE_DEVICES=1 python train.py --shared-stream /dev/shm/batches --shared-stream-reader 1 ... &

It ends when all trainings have ended.
"""

import os
from dataclasses import dataclass

import tyro

from config import TrainingConfig
from data_loader import stream
from data_loader.shared_stream import BatchRing, data_kind, serve
from model.modules import get_feature_cls


@dataclass(kw_only=True)
class ServerConfig(TrainingConfig):
    readers: int = 2
    """Number of trainings that read the stream."""

    slots: int = 16
    """Number of batches in shared memory."""

    ids: int = 96
    """Room for so many active features per position and side, on average. A slot takes 24 + 8 * ids bytes a position."""


def main():
    args = tyro.cli(ServerConfig)
    if not args.shared_stream or not args.datasets:
        raise SystemExit("--shared-stream and the datasets are needed")
    features = "+".join(
        f.INPUT_FEATURE_NAME for f in get_feature_cls(args.nnue_config.features)
    )
    ls_keys = args.nnue_config.model_config.ls_keys
    handle = stream.create_sparse_batch_stream(
        features.encode("utf-8"),
        args.num_workers,
        list(args.datasets),
        args.batch_size,
        True,
        args.dataloader_config,
        None,
        None,
        args.dataloader_io_config,
        ls_keys=ls_keys,
    )
    ring = BatchRing.create(
        args.shared_stream,
        args.readers,
        args.batch_size,
        args.slots,
        args.ids,
        data_kind(features, ls_keys),
    )
    print(
        f"{args.shared_stream}: {args.slots} batches of {args.batch_size} positions, "
        f"{ring.memory.nbytes / 1e9:.1f} GB, for {args.readers} trainings",
        flush=True,
    )
    try:
        serve(ring, handle)
    finally:
        os.remove(args.shared_stream)
        stream.destroy_sparse_batch_stream(handle)


if __name__ == "__main__":
    main()
