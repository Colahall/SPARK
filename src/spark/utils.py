# Copyright (c) 2025 Colahall, LLC <about@colahall.io>
# SPDX-License-Identifier: GPL-3.0-or-later
"""Collection of utility functions for signal processing."""

import numpy as np
import numpy.typing as npt

__all__ = ["db20", "undb20", "db10", "undb10", "nextpow2", "phasor"]

# A small constant to prevent log(0) errors
DB_EPS = np.finfo(float).eps


def db20(x: npt.ArrayLike, eps: float = DB_EPS) -> np.ndarray | float:
    """
    Compute the 20 dB scale of a real-valued array :math:`x`.

    Parameters
    ----------
    x : ArrayLike
        Input array or scalar.
    eps : float, optional
        Small positive value to avoid numerical instability. Defaults to machine epsilon.

    Returns
    -------
    ndarray or float
        The input transformed by the 20 dB scale.
    """
    x_arr = np.asanyarray(x)
    return 20 * np.log10(np.maximum(np.abs(x_arr), eps))


def undb20(x: npt.ArrayLike) -> np.ndarray | float:
    """
    Convert a value from decibels (dB) to linear amplitude.

    This function interprets the input `x` as a magnitude in decibels (dB)
    and returns the corresponding linear amplitude using the formula:

        amplitude = 10^(x / 20)

    Parameters
    ----------
    x : ndarray or float
        Value(s) in decibels (dB). Can be a scalar or a NumPy array.

    Returns
    -------
    ndarray or float
        Linear amplitude corresponding to the input dB value(s).

    Examples
    --------
    >>> undb20(0)
    1.0
    >>> undb20(20)
    10.0
    >>> undb20([-6, 0, 6])
    array([0.50118723, 1.0, 1.99526231])
    """
    return 10 ** (np.asanyarray(x) / 20)


def db10(x: npt.ArrayLike, eps: float = DB_EPS) -> np.ndarray | float:
    """
    Compute the 10 dB scale of a real-valued array :math:`x`.

    Parameters
    ----------
    x : ArrayLike or float
        Input array.
    eps : float, optional
        Small positive value to avoid numerical instability (default: DB_EPS).

    Returns
    -------
    ArrayLike or float
        The input array transformed by the 10 dB scale.

    Notes
    -----
    This function is useful for normalizing audio signals to a common level.
    """
    x_arr = np.asanyarray(x)
    return 10 * np.log10(np.maximum(np.abs(x_arr), eps))


def undb10(x: npt.ArrayLike) -> np.ndarray | float:
    """
    Convert a value from decibels (dB) to linear power ratio.

    This function interprets the input `x` as a power level in decibels (dB)
    and returns the corresponding linear ratio using the formula:

        power = 10^(x / 10)

    Parameters
    ----------
    x : ndarray or float
        Value(s) in decibels (dB). Can be a scalar or a NumPy array.

    Returns
    -------
    ndarray or float
        Linear power ratio corresponding to the input dB value(s).

    Examples
    --------
    >>> undb10(0)
    1.0
    >>> undb10(10)
    10.0
    >>> undb10([3, 6, 9])
    array([1.99526231, 3.98107171, 7.94328235])
    """
    return 10 ** (np.asanyarray(x) / 10)


def nextpow2(x: int) -> int:
    """
    Calculate the smallest power of 2 that is greater than or equal to x.

    This implementation uses efficient bitwise operations.

    Parameters
    ----------
    x : int
        Input value. Must be a positive integer.

    Returns
    -------
    int
        The smallest power of 2 that is greater than or equal to x.

    Raises
    ------
    ValueError
        If x is not a positive integer.
    """
    if x <= 0:
        raise ValueError("Input must be a positive integer")

    return 1 << ((x) - 1).bit_length()


def phasor(freq: float, n: int, phase0: float = 0.0) -> np.ndarray:
    """
    Generate a numerically stable phasor phase ramp in [0,1).

    Parameters
    ----------
    freq : float
        Frequency in cycles per sample (f / fs).
    n : int
        Number of samples to generate.
    phase0 : float, optional
        Initial phase in [0,1). Default is 0.0.

    Returns
    -------
    np.ndarray
        Array of length n, containing phase values in [0,1).
    """
    if not 0 <= freq < 1.0:
        raise ValueError("Frequency must be in the range [0, 1).")

    # Use fixed point to compute the phasor signal to avoid float drift
    scale = 1 << 32
    scale_inv = 1 / scale
    mask = scale - 1

    phase0 = phase0 - np.floor(phase0)
    step = int(freq * scale)
    start = int(phase0 * scale)

    # DC output if step is zero
    if step == 0:
        return np.full(n, phase0, dtype=float)

    # Vectorized accumulator: start + k*step, wrapped to 32 bits
    k = np.arange(n, dtype=np.uint64)  # 0..n-1
    acc = (start + k * step) & mask

    return acc.astype(float) * scale_inv


def frequency_axis(
    f_min: float,
    f_max: float,
    *,
    fs: float = 48000,
    num_points: int = 512,
    log_scale: bool = False,
    include_nyquist: bool = False,
) -> np.ndarray:
    """
    Generate a frequency axis for signal processing applications.

    Creates a frequency array suitable for plotting frequency responses or other
    visualizations. Supports both linear and logarithmic scaling.

    Parameters
    ----------
    f_min : float
        Minimum frequency in Hz. Must be > 0 for log scale.
    f_max : float
        Maximum frequency in Hz. Must not exceed the Nyquist frequency (fs/2).
    fs : float, optional
        Sampling frequency in Hz. Default is 48000.
    num_points : int, optional
        Number of frequency points to generate. Default is 512.
    log_scale : bool, optional
        If True, use logarithmic frequency spacing. Default is False.
    include_nyquist : bool, optional
        If True, include the Nyquist frequency as the last point. This is
        only relevant when f_max equals the Nyquist frequency. Default is False.

    Returns
    -------
    np.ndarray
        Array of frequency values in Hz.

    Raises
    ------
    ValueError
        If parameters are invalid (e.g., f_max > Nyquist, or f_min <= 0 for log scale).
    """
    nyquist = fs / 2.0

    if f_max > nyquist:
        raise ValueError(
            f"f_max ({f_max} Hz) cannot exceed the Nyquist frequency ({nyquist} Hz)."
        )
    if f_min < 0:
        raise ValueError("f_min cannot be negative.")

    # Determine the endpoint for the frequency range generators
    # This matters most when f_max is exactly the Nyquist frequency
    endpoint = include_nyquist if np.isclose(f_max, nyquist) else True

    if log_scale:
        if f_min <= 0:
            raise ValueError("f_min must be positive for a logarithmic scale.")
        return np.logspace(
            np.log10(f_min), np.log10(f_max), num=num_points, endpoint=endpoint
        )

    return np.linspace(f_min, f_max, num=num_points, endpoint=endpoint)
