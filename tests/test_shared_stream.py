import os
import subprocess
import threading

import pytest
import torch
from test_dataloader_read_balance import SKIP_ALL_OFF, _build_generator

from data_loader import stream
from data_loader.config import DEFAULT_LS_KEYS, DataloaderDDPConfig
from data_loader.shared_stream import (
    ENDED,
    BatchRing,
    SharedBatchProvider,
    data_kind,
    serve,
)

FEATURES = "Full_Threats+PP_3Wide+K32H3"
BATCH_SIZE = 4096
SLOTS = 4


@pytest.fixture(scope="module")
def binpack(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("shared_stream") / "positions.binpack")
    subprocess.run([_build_generator(), path, "200000", "7"], check=True)
    return path


@pytest.fixture
def served(binpack, tmp_path, monkeypatch):
    """A running server; yields (path of the ring, the batches as the C++ loader made them)."""
    made = {}
    write = BatchRing.write

    def keep_and_write(ring, number, batch):
        made[number] = batch.get_tensors("cpu")
        return write(ring, number, batch)

    monkeypatch.setattr(BatchRing, "write", keep_and_write)
    handle = stream.create_sparse_batch_stream(
        FEATURES.encode(),
        2,
        [binpack],
        BATCH_SIZE,
        True,
        SKIP_ALL_OFF,
        DataloaderDDPConfig(0, 1),
    )
    path = str(tmp_path / "ring")
    kind = data_kind(FEATURES, DEFAULT_LS_KEYS)
    ring = BatchRing.create(path, 2, BATCH_SIZE, SLOTS, ids=160, kind=kind)
    server = threading.Thread(target=serve, args=(ring, handle))
    server.start()
    yield path, made
    ring.header[ENDED] = 1
    server.join()
    stream.destroy_sparse_batch_stream(handle)


def reader(path, number, **options):
    return SharedBatchProvider(
        path, number, FEATURES, BATCH_SIZE, ls_keys=DEFAULT_LS_KEYS, **options
    )


def test_every_reader_gets_every_batch_as_it_was_made(served):
    path, made = served
    batches = 5 * SLOTS
    got = {}

    def read(k):
        provider = reader(path, k)
        got[k] = [next(provider) for _ in range(batches)]
        provider.close()

    threads = [threading.Thread(target=read, args=(k,)) for k in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for k in range(2):
        for number in range(batches):
            for mine, original in zip(got[k][number], made[number], strict=True):
                assert torch.equal(mine, original)


def test_the_stream_waits_for_the_slowest_reader(served):
    path, made = served
    fast, slow = reader(path, 0), reader(path, 1)
    first = next(slow)
    for _ in range(SLOTS):
        next(fast)
    late = threading.Thread(target=next, args=(fast,))
    late.start()
    late.join(0.5)
    # The slow reader is done with batch 0 only, so there is room for one more.
    assert not late.is_alive()
    late = threading.Thread(target=next, args=(fast,))
    late.start()
    late.join(0.5)
    assert late.is_alive()
    slow.close()
    late.join(10)
    assert not late.is_alive()
    assert all(torch.equal(a, b) for a, b in zip(first, made[0], strict=True))


def test_other_features_are_refused(served):
    path, _ = served
    provider = SharedBatchProvider(path, 0, "K32H3", BATCH_SIZE, patience=1)
    with pytest.raises(RuntimeError, match="other features"):
        next(provider)


def test_no_server(tmp_path):
    with pytest.raises(RuntimeError, match="no stream"):
        next(reader(os.fspath(tmp_path / "nothing"), 0, patience=0.1))
