"""A training takes its batches from the ring of runs/feed4.py (env FEED = ring, FEED_ID = number of this reader) instead of opening a loader of its own."""

import ctypes
import heapq
import mmap
import os
import threading
import time


class RingProvider:
    concurrent_next = True

    def __init__(
        self,
        feature_set,
        filenames,
        batch_size,
        cyclic=True,
        num_workers=1,
        config=None,
        ddp_config=None,
        hll_config=None,
        io_config=None,
        use_pinned_memory=False,
        device="cpu",
        ls_keys="",
    ):
        self.batch_size, self.use_pinned_memory, self.device = (
            batch_size,
            use_pinned_memory,
            device,
        )
        self.filenames, self.config, self.hll_config = filenames, config, hll_config
        self.rooks = "rooks" in ls_keys.split(":")
        self.native_fetch_s = 0.0
        self._lock = threading.Lock()
        self._mem = None
        self._done = []
        self._next = 0
        self._ticket = 0

    @property
    def started(self):
        return self._mem is not None

    def _open(self):
        import numpy as np

        with self._lock:
            if self._mem is None:
                p = os.environ["FEED"]
                t0 = time.time()
                while True:
                    try:
                        fd = os.open(p, os.O_RDWR)
                        n = os.fstat(fd).st_size
                        if n > 4096:
                            mm = mmap.mmap(fd, n)
                            m = np.frombuffer(mm, dtype=np.uint8)
                            H = m[:4096].view(np.int64)
                            if H[0] == 20261227:
                                break
                            del H, m
                        os.close(fd)
                    except FileNotFoundError:
                        pass
                    if time.time() - t0 > 900:
                        raise RuntimeError("no ring at " + p)
                    time.sleep(0.5)
                self.H, self.id = H, int(os.environ.get("FEED_ID", "0"))
                assert H[3] == self.batch_size, (int(H[3]), self.batch_size)
                self.base = m.ctypes.data
                self._ticket = self._next = int(H[64 + self.id])
                self._mem = m
                print(
                    f"[ring] reader {self.id} of {int(H[7])}, starts at batch {self._ticket}",
                    flush=True,
                )
        return self._mem

    def __iter__(self):
        return self

    def __next__(self):
        import numpy as np

        from data_loader._native import SparseBatch

        m = self._open()
        H = self.H
        SL, SB, B, want = int(H[1]), int(H[2]), int(H[3]), int(H[4])
        t0 = time.perf_counter()
        with self._lock:
            s = self._ticket
            self._ticket += 1
        if want and s >= want:
            raise StopIteration
        off = 4096 + (s % SL) * SB
        w = m[off : off + 64].view(np.int64)
        n = 0
        while int(w[0]) != s:
            if H[6]:
                raise StopIteration
            time.sleep(0.0003)
            n += 1
            if n > 2000000:
                raise RuntimeError("the ring stands still")
        with self._lock:
            self.native_fetch_s += time.perf_counter() - t0
        size = int(w[1])
        f = ctypes.cast(self.base + off + 4096, ctypes.POINTER(ctypes.c_float))
        k = ctypes.cast(self.base + off + 4096 + 12 * B, ctypes.POINTER(ctypes.c_int))
        b = SparseBatch(
            int(w[5]), size, f, None, None, int(w[2]), int(w[3]), int(w[4]), k
        )
        r = b.get_tensors(self.device, use_pinned_memory=self.use_pinned_memory)
        if H[8] and not self.rooks:
            r = (
                *r[:6],
                r[6] >> 1,
            )  # the stream counts the cases with the key 'rooks' behind; a network without that key drops the last bit
        assert H[8] or not self.rooks, "this network needs a stream with the key rooks"
        with self._lock:
            heapq.heappush(self._done, s)
            while self._done and self._done[0] == self._next:
                heapq.heappop(self._done)
                self._next += 1
            H[64 + self.id] = self._next
        return r

    def set_initial_hll(self, *a, **k):
        pass

    def get_unique_stats(self):
        return 0, 0, 0

    def get_hll_state(self):
        return b""

    def get_io_stats(self):
        return []
