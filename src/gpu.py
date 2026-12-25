"""CUDA module compilation for double-precision kernels."""
import cupy as cp


def module(code):
    return cp.RawModule(code=code, options=("--std=c++17", "--fmad=false", "--prec-div=true"))
