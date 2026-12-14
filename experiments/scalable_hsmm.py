"""Moved to the package: the scalable estimators now live in smm/scalable.py.

This shim keeps old imports (`from experiments import scalable_hsmm as SH`) working;
new code should use `from smm import scalable as SH` or
`from smm.scalable import StudentHSMM, KernelHSMM`.
"""
from smm.scalable import *  # noqa: F401,F403
from smm.scalable import (  # noqa: F401
    KernelHSMM, Lattice, Pairs, StudentHSMM, subset_sum, superset_sum,
)
