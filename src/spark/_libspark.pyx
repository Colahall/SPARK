# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
# distutils: name=spark._libspark

# SPDX-License-Identifier: GPL-3.0-or-later
"""
SPARK: Signal Processing Algorithms, Routines, and Kernels

A collection of tools for audio signal processing, including
equalization and filter design utilities.

Modules
-------
_libspark:   Wrapper to C shared object

Author
------
Ayan Shafqat <ashafq@colahall.io>

Copyright
---------
Copyright (c) 2025 Colahall, LLC <about@colahall.io>

License
-------

This file is part of SPARK.

SPARK is free software: you can redistribute it and/or modify it under the
terms of the GNU General Public License as published by the Free Software
Foundation, either version 3 of the License, or (at your option) any later
version.

SPARK is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE. See the GNU General Public License for more details.

You should have received a copy of the GNU General Public License along with
SPARK. If not, see <https://www.gnu.org/licenses/>.
"""

import numpy as np
from libc.stdint cimport uint32_t, uintptr_t

# C Header Files
cdef extern from "spark/version.h":
    cdef uint32_t SPARK_ABI_VERSION

cdef extern from "spark/libspark_api.h":
    cdef int SPARK_SUCCESS
    const char *spark_version() nogil

cdef extern from "spark/block.h":
    cdef uint32_t SPARK_FMT_F32
    cdef uint32_t SPARK_LAYOUT_INTERLEAVED
    cdef uint32_t SPARK_LAYOUT_PLANAR
    cdef uint32_t SPARK_LAYOUT_PTRPTR
    cdef uint32_t SPARK_BLOCK_PROCESS

    ctypedef struct spark_buffer_t:
        void*    base
        uint32_t channels
        uint32_t samples
        uint32_t flags

    ctypedef struct spark_block_t:
        uint32_t abi_version
        uint32_t struct_size
        spark_buffer_t input
        spark_buffer_t output

cdef extern from "spark/simd_f32x4.h":
    cdef int SPARK_SIMD_FLOAT4_LANES

cdef extern from "spark/iir_filter.h":
    cdef uint32_t SPARK_SOSFILT_INDEPENDENT_SOS
    cdef uint32_t SPARK_SOSFILT_SHARE_SOS

    ctypedef struct spark_sosfilt_f32_t:
        spark_block_t   header
        const float*    coefficients
        float*          states
        float*          scratch
        uint32_t        n_stages
        uint32_t        flags

    int spark_sosfilt_f32(spark_sosfilt_f32_t* self)
    int spark_sosfilt_simd_f32(spark_sosfilt_f32_t* self)

cdef unsigned int _spark_block_flags_planar_f32() nogil:
    return SPARK_FMT_F32 | SPARK_LAYOUT_PLANAR | SPARK_BLOCK_PROCESS

def make_ptrptr(const float[:, ::1] mv):
    cdef Py_ssize_t C = mv.shape[0]
    # Allocate a numpy array of uintptr_t (machine-size integers)
    ptrs = np.empty(C, dtype=np.uintp)

    for i in range(C):
        ptrs[i] = <uintptr_t>&mv[i, 0]

    return ptrs

def version() -> str:
    """Return libspark version string."""
    # Defensive: handle NULL just in case
    cdef const char *p = spark_version()
    return p.decode('utf-8') if p != NULL else ""

def sosfilt_f32(
    const float[:, ::1] x,         # shape: (channels, frames), dtype=float32
    float[:, ::1] y,               # shape: (channels, frames), dtype=float32
    const float[::1] coeffs,       # 6*n_stages (share_sos) or channels*6*n_stages
    float[::1] states,             # channels*n_stages*2
    *,
    bint share_sos = True,
):
    """
    Run SOS IIR on a block of audio.

    Parameters
    ----------
    x : (C, N) float32 memoryview/ndarray
        Input buffer, channels-first (planar). Must match y’s shape.
    y : (C, N) float32 memoryview/ndarray
        Output buffer, channels-first (planar).
    coeffs : float32[...]
        SOS coefficients. If share_sos=True, expect 5*n_stages values total.
        If share_sos=False, expect channels*5*n_stages values total.
    states : float32[...]
        Filter state; length must be channels*n_stages*2.
    share_sos : bool
        If True, all channels share one set of SOS; else per-channel sets.

    Returns
    -------
    None (results written into y)
    """
    cdef unsigned int C, N
    cdef size_t need_states, need_coeffs
    cdef unsigned int flags
    cdef spark_block_t blk
    cdef spark_sosfilt_f32_t cfg

    if x.ndim != 2 or y.ndim != 2:
        raise ValueError("x and y must be 2-D (channels, frames) float32")

    C = <unsigned int>x.shape[0]
    N = <unsigned int>x.shape[1]
    coeffs_per_stage = <size_t>(5)
    states_per_stage = <size_t>(2)

    if y.shape[0] != C or y.shape[1] != N:
        raise ValueError("x and y must have identical shape (channels, frames)")

    # Infer n_stages from the coefficients array
    cdef size_t divisor
    if share_sos:
        divisor = coeffs_per_stage
    else:
        divisor = C * coeffs_per_stage

    if coeffs.shape[0] % divisor != 0:
        raise ValueError(
            f"Coefficient array length ({coeffs.shape[0]}) is not a multiple "
            f"of the expected size per set of stages ({divisor})."
        )
    n_stages = coeffs.shape[0] // divisor


    # Validate state length
    need_states = <size_t>C * n_stages * states_per_stage

    if states.shape[0] < need_states:
        raise ValueError(f"states too small: need >= {need_states} floats")

    # Fill spark_block_t
    blk.abi_version = SPARK_ABI_VERSION
    blk.struct_size = sizeof(spark_block_t)

    # Construct ptr-to-ptr for input and output
    ptr_x = make_ptrptr(x)
    ptr_y = make_ptrptr(y)
    cdef uintptr_t px_uintptr = <uintptr_t>ptr_x.ctypes.data
    cdef uintptr_t py_uintptr = <uintptr_t>ptr_y.ctypes.data
    cdef float** px = <float**>px_uintptr
    cdef float** py = <float**>py_uintptr

    blk.input.base     = <void*>px
    blk.input.channels = C
    blk.input.samples  = N
    blk.input.flags    = SPARK_FMT_F32 | SPARK_LAYOUT_PTRPTR

    blk.output.base     = <void*>py
    blk.output.channels = C
    blk.output.samples  = N
    blk.output.flags    = SPARK_FMT_F32 | SPARK_LAYOUT_PTRPTR

    # Fill sosfilt config
    cfg.header       = blk
    cfg.coefficients = <const float*>(&coeffs[0])
    cfg.states       = <float*>(&states[0])
    cfg.scratch      = <float*>(NULL)
    cfg.n_stages     = n_stages
    cfg.flags        = SPARK_SOSFILT_SHARE_SOS if share_sos else SPARK_SOSFILT_INDEPENDENT_SOS

    # Call into libspark
    cdef status = spark_sosfilt_f32(&cfg)

    if status != SPARK_SUCCESS:
        raise RuntimeError(f"sosfilt_f32 failed with status code {status}")

    return status


def sosfilt_simd_f32(
    const float[:, ::1] x,         # shape: (channels, frames), dtype=float32
    float[:, ::1] y,               # shape: (channels, frames), dtype=float32
    const float[::1] coeffs,       # 6*n_stages (share_sos) or channels*6*n_stages
    float[::1] states,             # channels * n_stages * 2
    float[::1] scratch,            # scratch buffer, 4 * samples
    *,
    bint share_sos = True,
):
    """
    Run SOS IIR on a block of audio utilizing SIMD instructions.

    Parameters
    ----------
    x : (C, N) float32 memoryview/ndarray
        Input buffer, channels-first (planar). Must match y’s shape.
    y : (C, N) float32 memoryview/ndarray
        Output buffer, channels-first (planar).
    coeffs : float32[...]
        SOS coefficients. If share_sos=True, expect 5*n_stages values total.
        If share_sos=False, expect channels*5*n_stages values total.
    states : float32[...]
        Filter state; length must be channels*n_stages*2.
    scratch : float32[N]
        Scratch buffer; length must be 4*N.
    share_sos : bool
        If True, all channels share one set of SOS; else per-channel sets.

    Returns
    -------
    None (results written into y)
    """
    cdef unsigned int C, N
    cdef size_t need_states, need_coeffs
    cdef unsigned int flags
    cdef spark_block_t blk
    cdef spark_sosfilt_f32_t cfg

    if x.ndim != 2 or y.ndim != 2:
        raise ValueError("x and y must be 2-D (channels, frames) float32")

    C = <unsigned int>x.shape[0]
    N = <unsigned int>x.shape[1]
    coeffs_per_stage = <size_t>(5)
    states_per_stage = <size_t>(2)

    if y.shape[0] != C or y.shape[1] != N:
        raise ValueError("x and y must have identical shape (channels, frames)")

    # Infer n_stages from the coefficients array
    cdef size_t divisor
    if share_sos:
        divisor = coeffs_per_stage
    else:
        divisor = C * coeffs_per_stage

    if coeffs.shape[0] % divisor != 0:
        raise ValueError(
            f"Coefficient array length ({coeffs.shape[0]}) is not a multiple "
            f"of the expected size per set of stages ({divisor})."
        )
    n_stages = coeffs.shape[0] // divisor


    # Validate state length
    need_states = <size_t>(C * n_stages * states_per_stage)

    if states.shape[0] < need_states:
        raise ValueError(
            f"states too small: need >= {need_states} floats (have {states.shape[0]})"
        )

    # Validate scratch buffer length
    need_scratch = <size_t>(N * SPARK_SIMD_FLOAT4_LANES)

    if scratch.shape[0] < need_scratch:
        raise ValueError(
            f"scratch buffer too small: need >= {need_scratch} floats (have {scratch.shape[0]})"
        )

    # Fill spark_block_t
    blk.abi_version = SPARK_ABI_VERSION
    blk.struct_size = sizeof(spark_block_t)

    # Construct ptr-to-ptr for input and output
    ptr_x = make_ptrptr(x)
    ptr_y = make_ptrptr(y)
    cdef uintptr_t px_uintptr = <uintptr_t>ptr_x.ctypes.data
    cdef uintptr_t py_uintptr = <uintptr_t>ptr_y.ctypes.data
    cdef float** px = <float**>px_uintptr
    cdef float** py = <float**>py_uintptr

    blk.input.base     = <void*>px
    blk.input.channels = C
    blk.input.samples  = N
    blk.input.flags    = SPARK_FMT_F32 | SPARK_LAYOUT_PTRPTR

    blk.output.base     = <void*>py
    blk.output.channels = C
    blk.output.samples  = N
    blk.output.flags    = SPARK_FMT_F32 | SPARK_LAYOUT_PTRPTR

    # Fill sosfilt config
    cfg.header       = blk
    cfg.coefficients = <const float*>(&coeffs[0])
    cfg.states       = <float*>(&states[0])
    cfg.scratch      = <float*>(&scratch[0])
    cfg.n_stages     = n_stages
    cfg.flags        = SPARK_SOSFILT_SHARE_SOS if share_sos else SPARK_SOSFILT_INDEPENDENT_SOS

    # Call into libspark
    cdef status = spark_sosfilt_simd_f32(&cfg)

    if status != SPARK_SUCCESS:
        raise RuntimeError(f"sosfilt_f32 failed with status code {status}")

    return status