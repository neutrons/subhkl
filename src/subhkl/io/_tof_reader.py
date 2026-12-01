"""Worker of ``events.read_tof_parallel``: decompress one slice of
``events/tof`` into a shared-memory block.

usage: python -m subhkl.io._tof_reader FILE LO HI SHARED_MEMORY_NAME AT
"""

import sys
from multiprocessing import resource_tracker, shared_memory

import h5py
import numpy as np


def main(filename, lo, hi, name, at):
    shm = shared_memory.SharedMemory(name=name)
    # the block belongs to the parent: this process must not unlink it on exit
    resource_tracker.unregister(shm._name, "shared_memory")
    try:
        out = np.ndarray((shm.size // 4,), dtype=np.float32, buffer=shm.buf)
        with h5py.File(filename, "r") as f:
            f["events/tof"].read_direct(out, np.s_[lo:hi], np.s_[at : at + hi - lo])
        del out
    finally:
        shm.close()


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], int(sys.argv[5]))
