"""One stream of training batches for several trainings on the same machine.

serve_batches.py opens the C++ loader once and copies every batch into a ring of slots in shared
memory. The trainings take their batches from there (SharedBatchProvider) instead of opening a
loader each, so a position is decoded once and not once a training, and all trainings see the same
batches in the same order. A slot is written again when every reader is done with it: the slowest
training sets the pace.
"""

import atexit
import ctypes
import itertools
import mmap
import os
import threading
import time
import zlib

import numpy as np
import torch

from . import stream
from ._native import SparseBatch

PAGE = 4096
MAGIC = 0x4E4E55452D52494E

# int64 fields of the first page. From DONE on: how many batches each reader is done with.
MAGIC_FIELD, DATA_KIND, BATCH_SIZE, SLOTS, SLOT_BYTES, READERS, ENDED = range(7)
PRESKIP, TOTAL, UNIQUE, WRITTEN = range(8, 12)
DONE = 64
MAX_READERS = PAGE // 8 - DONE
GONE = 1 << 62

# int64 fields at the start of a slot. The batch itself follows on the next page.
NUMBER, NUM_INPUTS, NUM_WHITE, NUM_BLACK, MAX_ACTIVE = range(5)


def data_kind(feature_set: str, ls_keys: str) -> int:
    """Readers and writer have to agree on what a batch holds."""
    return zlib.crc32(f"{feature_set} {ls_keys}".encode())


class BatchRing:
    """The shared memory: a page of counters, then the slots."""

    def __init__(self, path: str, size: int | None = None):
        """Opens the ring at ``path``, or creates it with ``size`` bytes."""
        create = size is not None
        fd = os.open(
            path, os.O_RDWR | (os.O_CREAT | os.O_TRUNC if create else 0), 0o600
        )
        try:
            if create:
                # Takes the memory now: a full /dev/shm is an error here, not a crash later.
                os.posix_fallocate(fd, 0, size)
            memory = mmap.mmap(fd, os.fstat(fd).st_size)
        finally:
            os.close(fd)
        self.memory = np.frombuffer(memory, dtype=np.uint8)
        self.header = self.memory[:PAGE].view(np.int64)

    @classmethod
    def create(
        cls, path: str, readers: int, batch_size: int, slots: int, ids: int, kind: int
    ) -> "BatchRing":
        """``ids``: room for so many active features per position and side, on average."""
        if not 1 <= readers <= MAX_READERS:
            raise ValueError(f"readers must be between 1 and {MAX_READERS}")
        batch_bytes = 4 * batch_size * (3 + 3 + 2 * ids) + 8
        slot_bytes = PAGE + (batch_bytes + PAGE - 1) // PAGE * PAGE
        ring = cls(path, PAGE + slots * slot_bytes)
        header = ring.header
        header[DATA_KIND] = kind
        header[BATCH_SIZE] = batch_size
        header[SLOTS] = slots
        header[SLOT_BYTES] = slot_bytes
        header[READERS] = readers
        for number in range(slots):
            ring.slot(number)[NUMBER] = -1
        header[MAGIC_FIELD] = MAGIC
        return ring

    @classmethod
    def open(cls, path: str, kind: int, batch_size: int, patience: float):
        """Waits up to ``patience`` seconds for the server to create the ring."""
        deadline = time.monotonic() + patience
        while True:
            if os.path.exists(path) and os.path.getsize(path) > PAGE:
                ring = cls(path)
                if ring.header[MAGIC_FIELD] == MAGIC:
                    break
            if time.monotonic() > deadline:
                raise RuntimeError(f"no stream of batches at {path}")
            time.sleep(0.5)
        if ring.header[DATA_KIND] != kind or ring.header[BATCH_SIZE] != batch_size:
            raise RuntimeError(
                f"the stream at {path} has batches of {ring.header[BATCH_SIZE]} positions "
                "or other features or layer-stack keys than this training"
            )
        return ring

    def slot(self, number: int) -> np.ndarray:
        """The int64 fields of the slot for this batch."""
        offset = PAGE + number % int(self.header[SLOTS]) * int(self.header[SLOT_BYTES])
        return self.memory[offset : offset + PAGE].view(np.int64)

    def wait_until(self, condition) -> bool:
        """False when the stream has ended before ``condition()`` became true."""
        while not condition():
            if self.header[ENDED]:
                return False
            time.sleep(0.0003)
        return True

    def write(self, number: int, batch: SparseBatch) -> bool:
        """Puts the batch into its slot as soon as every reader has left it."""
        header = self.header
        done = header[DONE : DONE + header[READERS]]
        if not self.wait_until(lambda: done.min() > number - header[SLOTS]):
            return False
        floats = 4 * 3 * batch.size
        ids = 4 * (
            3 * batch.size
            + 2
            + batch.num_active_white_features
            + batch.num_active_black_features
        )
        if PAGE + floats + ids > header[SLOT_BYTES]:
            raise RuntimeError("the batch has too many active features, raise --ids")
        slot = self.slot(number)
        slot[NUMBER] = -1
        data = slot.ctypes.data + PAGE
        ctypes.memmove(data, batch.is_white, floats)
        ctypes.memmove(data + floats, batch.packed, ids)
        slot[NUM_INPUTS] = batch.num_inputs
        slot[NUM_WHITE] = batch.num_active_white_features
        slot[NUM_BLACK] = batch.num_active_black_features
        slot[MAX_ACTIVE] = batch.max_active_features
        slot[NUMBER] = number
        return True

    def read(self, number: int) -> SparseBatch | None:
        """The batch, still in its slot; None when the stream ends before it."""
        slot = self.slot(number)
        if not self.wait_until(lambda: slot[NUMBER] == number):
            return None
        size = int(self.header[BATCH_SIZE])
        data = slot.ctypes.data + PAGE
        return SparseBatch(
            num_inputs=int(slot[NUM_INPUTS]),
            size=size,
            is_white=ctypes.cast(data, ctypes.POINTER(ctypes.c_float)),
            num_active_white_features=int(slot[NUM_WHITE]),
            num_active_black_features=int(slot[NUM_BLACK]),
            max_active_features=int(slot[MAX_ACTIVE]),
            packed=ctypes.cast(data + 12 * size, ctypes.POINTER(ctypes.c_int)),
        )


def serve(ring: BatchRing, handle, copiers: int = 2) -> None:
    """Copies the batches of a native stream into the ring until every reader has gone."""
    numbers = itertools.count()
    lock = threading.Lock()
    header = ring.header

    def copy():
        try:
            while not header[ENDED]:
                batch = stream.fetch_next_sparse_batch(handle)
                if not batch:
                    break
                try:
                    with lock:
                        number = next(numbers)
                    if not ring.write(number, batch.contents):
                        break
                    with lock:
                        header[WRITTEN] = max(header[WRITTEN], number + 1)
                finally:
                    stream.destroy_sparse_batch(batch)
        finally:
            header[ENDED] = 1

    threads = [threading.Thread(target=copy, daemon=True) for _ in range(copiers)]
    for thread in threads:
        thread.start()
    while not header[ENDED]:
        time.sleep(1)
        header[PRESKIP : UNIQUE + 1] = stream.get_unique_position_stats(handle)
        if header[DONE : DONE + header[READERS]].min() >= GONE:
            header[ENDED] = 1
    for thread in threads:
        thread.join()


class SharedBatchProvider:
    """Batches of the shared stream, with the interface of SparseBatchProvider."""

    # next() is safe to call from several prefetch threads at once.
    concurrent_next = True

    def __init__(
        self,
        path: str,
        reader: int,
        feature_set: str,
        batch_size: int,
        use_pinned_memory: bool = False,
        device: str | torch.device = "cpu",
        ls_keys: str = "",
        patience: float = 900.0,
    ):
        """``reader``: the number of this training, different for each, from 0 on."""
        self.path = path
        self.reader = reader
        self.feature_set = feature_set
        self.batch_size = batch_size
        self.use_pinned_memory = use_pinned_memory
        self.device = device
        self.ls_keys = ls_keys
        self.patience = patience
        # Time spent waiting for the next batch of the stream, summed over all callers.
        self.native_fetch_s = 0.0
        self._ring = None
        self._next = 0
        self._in_use = set()
        self._closed = False
        self._lock = threading.Lock()

    @property
    def started(self) -> bool:
        return self._ring is not None

    def _get_ring(self) -> BatchRing:
        with self._lock:
            if self._ring is None:
                kind = data_kind(self.feature_set, self.ls_keys)
                ring = BatchRing.open(self.path, kind, self.batch_size, self.patience)
                if not 0 <= self.reader < ring.header[READERS]:
                    raise RuntimeError(f"the stream has {ring.header[READERS]} readers")
                # After a kill the training goes on with the batch where it stopped (the stream
                # has waited for it), after any other end with the newest one.
                done = int(ring.header[DONE + self.reader])
                self._next = int(ring.header[WRITTEN]) if done >= GONE else done
                ring.header[DONE + self.reader] = self._next
                self._ring = ring
                atexit.register(self.close)
            return self._ring

    @property
    def readers(self) -> int:
        """Number of trainings that read the stream."""
        return int(self._get_ring().header[READERS])

    def __iter__(self):
        return self

    def __next__(self) -> tuple[torch.Tensor, ...]:
        ring = self._get_ring()
        with self._lock:
            number = self._next
            self._next += 1
            self._in_use.add(number)
        t0 = time.perf_counter()
        batch = ring.read(number)
        elapsed = time.perf_counter() - t0
        if batch is None:
            raise RuntimeError(f"the server of {self.path} has ended")
        # Copies everything off the slot.
        tensors = batch.get_tensors(
            self.device, use_pinned_memory=self.use_pinned_memory
        )
        with self._lock:
            self.native_fetch_s += elapsed
            self._in_use.remove(number)
            if not self._closed:
                done = min(self._in_use, default=self._next)
                ring.header[DONE + self.reader] = done
        return tensors

    def close(self) -> None:
        """Lets the stream go on without this training; runs at its end by itself."""
        with self._lock:
            self._closed = True
            if self._ring is not None:
                self._ring.header[DONE + self.reader] = GONE

    def set_initial_hll(self, hll_bytes: bytes, total: int, preskip: int = 0) -> None:
        """The server counts the positions, not the trainings."""

    def get_unique_stats(self) -> tuple[int, int, int]:
        """(preskip, total, unique) of the whole stream; zeros before the first batch."""
        if self._ring is None:
            return 0, 0, 0
        return tuple(int(x) for x in self._ring.header[PRESKIP : UNIQUE + 1])

    def get_hll_state(self) -> bytes:
        return b""

    def get_io_stats(self) -> list[dict]:
        return []
