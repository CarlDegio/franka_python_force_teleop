from __future__ import annotations

import ctypes
import multiprocessing as mp
import time

import numpy as np


class SharedVectorChannel:
    """Single-writer, multi-reader lock-free vector channel."""

    def __init__(self, size: int, ctx: mp.context.BaseContext | None = None):
        if ctx is None:
            ctx = mp.get_context()
        self.size = size
        self.sequence = ctx.Value(ctypes.c_ulonglong, 0, lock=False)
        self.timestamp_ns = ctx.Value(ctypes.c_longlong, 0, lock=False)
        self.valid = ctx.Value(ctypes.c_bool, False, lock=False)
        self.values = ctx.Array(ctypes.c_double, size, lock=False)

    def publish(self, values: np.ndarray | list[float], timestamp_ns: int | None = None) -> None:
        seq = self.sequence.value
        if seq % 2 == 1:
            seq += 1
        self.sequence.value = seq + 1
        for index, value in enumerate(values):
            self.values[index] = float(value)
        self.timestamp_ns.value = time.monotonic_ns() if timestamp_ns is None else timestamp_ns
        self.valid.value = True
        self.sequence.value = seq + 2

    def read(self) -> tuple[np.ndarray, int] | None:
        if not self.valid.value:
            return None
        while True:
            seq_before = self.sequence.value
            if seq_before % 2 == 1:
                continue
            values = np.array(self.values[:], dtype=np.float64)
            timestamp_ns = int(self.timestamp_ns.value)
            valid = bool(self.valid.value)
            seq_after = self.sequence.value
            if seq_before == seq_after and seq_after % 2 == 0:
                if not valid:
                    return None
                return values, timestamp_ns
