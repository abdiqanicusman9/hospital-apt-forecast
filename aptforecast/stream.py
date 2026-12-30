"""Watches flows one at a time with little memory, for when there are too many to store.

Counting how many different machines somebody contacted normally means remembering all
of them. The counter here (HyperLogLog) keeps 256 small numbers instead, however many
there are, and is off by a few percent.
"""
import math
import sys
import time

import numpy as np

REGISTERS, BITS = 256, 8


def mix(x):
    """Spreads a number over 64 bits (splitmix64)."""
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return x ^ (x >> 31)


class Distinct:
    __slots__ = ("r",)

    def __init__(self):
        self.r = bytearray(REGISTERS)

    def add(self, item):
        h = mix(item)
        place, rest = h & (REGISTERS - 1), h >> BITS
        rank = 65 - BITS - rest.bit_length()
        if rank > self.r[place]:
            self.r[place] = rank

    def count(self):
        raw = 0.7213 / (1 + 1.079 / REGISTERS) * REGISTERS ** 2 / sum(2.0 ** -v for v in self.r)
        empty = self.r.count(0)
        return REGISTERS * math.log(REGISTERS / empty) if raw <= 2.5 * REGISTERS and empty else raw


class Watcher:
    """Keeps, per machine, the number of different peers and the bytes sent today."""

    def __init__(self):
        self.peers, self.sent = {}, {}

    def add(self, src, dst, size):
        c = self.peers.get(src)
        if c is None:
            c = self.peers[src] = Distinct()
        c.add(dst)
        self.sent[src] = self.sent.get(src, 0) + size


def run(flows=600_000, machines=400, seed=1):
    """A busy day: most machines talk to a few hundred others, a scanner to 60,000."""
    rng = np.random.default_rng(seed)
    src = rng.integers(0, machines, flows)
    dst = (rng.pareto(0.7, flows) * 40).astype(np.int64) % 60_000
    scan = rng.random(flows) < 0.15
    src[scan], dst[scan] = 0, rng.integers(0, 60_000, scan.sum())
    size = rng.integers(60, 1500, flows)
    rows = list(zip(src.tolist(), dst.tolist(), size.tolist()))

    w, start = Watcher(), time.perf_counter()
    for r in rows:
        w.add(*r)
    took = time.perf_counter() - start

    exact = {}
    for s, d, _ in rows:
        exact.setdefault(s, set()).add(d)
    error = [abs(w.peers[s].count() - len(v)) / len(v) for s, v in exact.items()]
    size_of = lambda sets: sum(sys.getsizeof(s) for s in sets) + sum(28 * len(s) for s in sets)
    return dict(flows=flows, flows_per_second=round(flows / took), mean_error=float(np.mean(error)), worst_error=float(np.max(error)),
                memory_kb=round(sum(sys.getsizeof(c.r) for c in w.peers.values()) / 1024), memory_exact_kb=round(size_of(exact.values()) / 1024),
                scanner_found=max(w.peers, key=lambda s: w.peers[s].count()) == 0)
