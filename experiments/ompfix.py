"""
Import this FIRST in any experiment script (before `smm`/torch), e.g.:
    import experiments.ompfix  # noqa: F401

On macOS, torch and LightGBM each bundle an OpenMP runtime (libomp). Two failure
modes result from mixing them in one process:
  * importing torch first, LightGBM second  -> hard segfault;
  * importing LightGBM first but running multi-threaded -> torch autograd deadlocks.

The robust single-process fix is: (1) pin OpenMP/MKL to one thread BEFORE any of
these libraries initialize, and (2) import LightGBM before torch. This module
does both (guarded, so it is a no-op where LightGBM is absent). Single-threading
is slower on large fits, so the full pipeline is meant to run in the background.
"""

import os

# Must be set before torch / lightgbm / numpy-MKL initialize their thread pools.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

try:
    import lightgbm  # noqa: F401  (must precede torch)
except Exception:
    pass


def pin_torch():
    """Call after torch is imported to also pin its intra-op thread count."""
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass
