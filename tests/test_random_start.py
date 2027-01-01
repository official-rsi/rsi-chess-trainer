"""--random-start: every stream begins each file at another chunk, and still reads all of it."""

import os
import subprocess
import tempfile

import pytest

from data_loader import stream
from data_loader.config import (
    DataloaderDDPConfig,
    DataloaderIOConfig,
    DataloaderSkipConfig,
)
from tests.test_dataloader_read_balance import _build_generator

PARTS = 6
POSITIONS = 20_000
SKIP_NOTHING = DataloaderSkipConfig(
    filtered=False,
    wld_filtered=False,
    random_fen_skipping=0,
    early_fen_skipping=-1,
    soft_early_fen_skipping=0,
    simple_eval_skipping=-1,
)


def _rows(files, batches, batch_size=256, cyclic=True, random_start=False):
    """The positions of a new stream: (score, White's first features) of each."""
    handle = stream.create_sparse_batch_stream(
        b"K32H3",
        1,
        files,
        batch_size,
        cyclic,
        SKIP_NOTHING,
        DataloaderDDPConfig(0, 1),
        None,
        DataloaderIOConfig(shuffle_buffer_entries=1024, random_start=random_start),
    )
    rows = []
    try:
        for _ in range(batches):
            batch = stream.fetch_next_sparse_batch(handle)
            if not batch:
                break
            _, _, white, _, _, score, _ = batch.contents.get_tensors("cpu")
            for s, w in zip(score.flatten().tolist(), white.tolist()):
                rows.append((s, *sorted(w)))
            stream.destroy_sparse_batch(batch)
    finally:
        stream.destroy_sparse_batch_stream(handle)
    return rows


@pytest.fixture(scope="module")
def parts():
    """One file of several chunks, and for each chunk the positions in it."""
    generator = _build_generator()
    with tempfile.TemporaryDirectory() as folder:
        whole = os.path.join(folder, "whole.binpack")
        contents = []
        with open(whole, "wb") as out:
            for i in range(PARTS):
                part = os.path.join(folder, f"part{i}.binpack")
                subprocess.run(
                    [generator, part, str(POSITIONS), str(77 + i)], check=True
                )
                with open(part, "rb") as f:
                    out.write(f.read())
                contents.append(
                    set(_rows([part], batches=POSITIONS // 256 - 8, random_start=False))
                )
        yield whole, contents


def _chunk_of(rows, contents):
    """The chunk most of the rows are from (the first positions of all games are alike)."""
    hits = [sum(r in c for r in rows) for c in contents]
    return hits.index(max(hits))


def test_streams_begin_at_different_chunks(parts):
    whole, contents = parts

    usual = {_chunk_of(_rows([whole], 1), contents) for _ in range(6)}
    assert usual == {0}

    random = {
        _chunk_of(_rows([whole], 1, random_start=True), contents) for _ in range(40)
    }
    assert len(random) >= 4, random


def test_nothing_is_left_out(parts):
    whole, contents = parts

    rows = _rows([whole], PARTS * POSITIONS // 256 + 16, random_start=True)
    seen = {
        _chunk_of(rows[i : i + 1024], contents)
        for i in range(0, len(rows) - 1024, 1024)
    }
    assert seen == set(range(PARTS))


def test_a_file_of_one_chunk_still_works(tmp_path):
    path = str(tmp_path / "one.binpack")
    subprocess.run([_build_generator(), path, "5000", "5"], check=True)
    assert len(_rows([path], 4, random_start=True)) == 4 * 256
