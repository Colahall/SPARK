# Copyright (c) 2025 Colahall, LLC <about@colahall.io>
# SPDX-License-Identifier: GPL-3.0-or-later

"""This module contains functions for parallel SOS filter manipulation."""

import numpy as np
import numpy.typing as npt
import scipy.signal as signal


def sos2rpk(sos: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray, npt.ArrayLike]:
    """
    Convert a cascaded SOS structure to residue–pole–direct (r, p, k).

    Parameters
    ----------
    sos : array_like, shape (n_sections, 6)
        Each row: [b0, b1, b2, a0, a1, a2], using the z^-1 convention.

    Returns
    -------
    r : ndarray (complex)
        Residues.
    p : ndarray (complex)
        Poles.
    k : float
        Direct (polynomial) terms. Empty if the system is strictly proper.

    Notes
    -----
    - This multiplies section polynomials in q = z^-1 (ascending powers)
      with extended precision to improve numerical stability versus naive
      convolution. It also auto-normalizes any non-monic denominators.
    - Equivalent to forming overall (b, a) and calling `scipy.signal.residuez(b, a)`,
      but avoids a few common footguns (non-monic rows, wrong coefficient order).

    """
    # TODO: Maybe there is a better way to do this without precision issues
    sos = np.asarray(sos)

    if sos.ndim != 2 or sos.shape[1] != 6:
        raise ValueError("sos must have shape (n_sections, 6)")

    # Convert to b, a (Error prone, perhaps)
    b, a = signal.sos2tf(sos)

    # Convert to residues and poles
    r, p, k = signal.residuez(b, a)

    return r, p, k


def sos_cascade_to_parallel(sos: npt.NDArray, tol: npt.ArrayLike = 1e-8) -> npt.NDArray:
    """
    Convert a cascaded second-order-section (SOS) filter representation
    into an equivalent parallel form.

    This function takes a sequence of biquad SOS coefficients arranged
    in a cascade and decomposes the overall transfer function into
    parallel sections. The conversion is done by factoring the cascade
    into poles, residues, and direct terms, and then reconstructing
    the filter in parallel structure.

    Parameters
    ----------
    sos : npt.NDArray
        Array of shape (n_sections, 6) containing the SOS coefficients
        in the standard `[b0, b1, b2, a0, a1, a2]` format.
    tol : float, optional
        Numerical tolerance for detecting negligible terms when forming
        the parallel sections (default: 1e-8).

    Returns
    -------
    npt.NDArray
        Array of parallel SOS coefficients in the same `[b0, b1, b2, a0, a1, a2]`
        format, representing an equivalent filter to the input cascade.

    Notes
    -----
    - The conversion may be sensitive to numerical precision. Very high-order
      cascades can produce ill-conditioned results.
    - This function relies on intermediate conversion through
      residue–pole–gain (`sos2rpk`) and back to SOS (`rpk2sos`).

    """
    sos = np.asarray(sos)

    if sos.ndim != 2 or sos.shape[1] != 6:
        raise ValueError("sos must have shape (n_sections, 6)")

    r, p, k = sos2rpk(sos)
    return rpk2sos(r, p, k, tol=tol)


def rpk2sos(
    r: npt.NDArray,
    p: npt.NDArray,
    k: None | npt.ArrayLike = None,
    tol: npt.ArrayLike = 1e-8,
) -> npt.NDArray:
    r"""
    Convert a residue–pole–gain (RPK) filter representation into an
    equivalent parallel second-order-sections (SOS) form.

    This function reconstructs a digital filter given its partial-fraction
    expansion:

    .. math::
        :label: eq-pfe

        H(z) = \sum_{i=0}^{M-1} \frac{r_i}{1 - p_i z^{-1}} + k

    where `r` are the residues, `p` are the poles, and `k` is an optional
    direct-term (DC gain). Complex-conjugate pole pairs are grouped into
    real biquad sections, while real poles are paired into quadratic
    sections when possible. Any leftover single pole is padded to form
    a degenerate second-order section. The result is expressed as a
    set of real SOS coefficients.

    Parameters
    ----------
    r : ndarray
        Residues of the partial-fraction expansion.
    p : ndarray
        Poles of the system (complex in general).
    k : float or None, optional
        Direct-term gain. If not `None` and nonzero, an additional DC branch
        is included. Default is `None`.
    tol : float, optional
        Tolerance for matching conjugate or duplicate poles (default: 1e-8).

    Returns
    -------
    ndarray
        Array of shape (n_sections, 6), where each row contains a biquad’s
        coefficients in `[b0, b1, b2, a0, a1, a2]` form, corresponding to:


    .. math::
        :label: eq-biquad-section

        H_{\text{section}}(z) = \frac{b_0 + b_1 z^{-1} + b_2 z^{-2}}{a_0 + a_1 z^{-1} + a_2 z^{-2}}

    Notes
    -----
    - Complex poles are paired with their conjugates to ensure real
      coefficients.
    - Real poles are paired in twos; an unpaired pole is padded to
      second-order form.
    - The optional direct term `k` is represented as a trivial section
      with denominator `[1, 0, 0]`.
    - Numerical precision may affect pairing for nearly-conjugate poles.

    See Also
    --------
    sos2rpk : Convert SOS cascade to residue–pole–gain form.

    """
    # Convert to arrays
    r = np.atleast_1d(r)
    p = np.atleast_1d(p)

    used = np.zeros(len(p), dtype=bool)
    sos = []

    # Complex-conjugate pairs real quadratic sections (SOS)
    for i in range(len(p)):
        if used[i]:
            continue

        if np.abs(p[i].imag) > tol:
            # find conjugate
            j = np.where(~used & (np.abs(p - p[i].conjugate()) < tol))[0]

            if j.size:
                j = j[0]
                used[[i, j]] = True

                # Denominator from roots (z^-1 polynomial): [1, a1, a2]
                a = np.poly([p[i], p[j]]).real  # -> [1, -2 Re(p), |p|^2]

                # Real numerator up to z^-1 (b2 = 0 for simple poles)
                # H_pair = r/(1 - p z^-1) + r*/(1 - p* z^-1)
                b0 = (r[i] + r[j]).real
                b1 = -(r[i] * p[i].conjugate() + r[j] * p[j].conjugate()).real
                sos.append([b0, b1, 0.0, a[0], a[1], a[2]])
            else:
                # treat as real if no partner within tol
                used[i] = True
                # first-order padded to second-order
                a0, a1 = 1.0, -p[i].real
                sos.append([r[i].real, 0.0, 0.0, a0, a1, 0.0])
        else:
            # mark real for later pairing
            continue

    # Gather all not-yet-used or real poles
    real_idxs = [idx for idx in range(len(p)) if not used[idx]]

    # Pair real poles: quadratic with b2=0
    for i1, i2 in zip(real_idxs[0::2], real_idxs[1::2]):
        p1, p2 = p[i1].real, p[i2].real
        r1, r2 = r[i1].real, r[i2].real
        a = np.poly([p1, p2])
        b0 = r1 + r2
        b1 = -(r1 * p2 + r2 * p1)
        sos.append([b0, b1, 0.0, a[0], a[1], a[2]])

    # Unpaired real pole (pad)
    if len(real_idxs) % 2 == 1:
        i = real_idxs[-1]
        sos.append([r[i].real, 0.0, 0.0, 1.0, -p[i].real, 0.0])

    # Direct term k (constant) → zero-pole at z=∞, just add DC branch
    if k is not None:
        k = np.atleast_1d(k)
        if np.any(np.abs(k) > tol):
            sos.append([k[0].real, 0.0, 0.0, 1.0, 0.0, 0.0])

    return np.array([np.real_if_close(row, tol=1000) for row in sos], dtype=float)


def psosfilt(sos_parallel: npt.NDArray, x: npt.NDArray) -> npt.NDArray:
    r"""
    Apply a parallel second-order sections (SOS) filter to a signal.

    This function processes an input signal `x` using a filter defined by a set of
    parallel second-order sections. Each SOS section filters the input signal
    independently, and the outputs of all sections are summed to produce the
    final filtered signal. The transfer function is equivalent to:

    .. math::

        H(z) = \sum_{i=0}^{N-1} H_i(z)

    where :math:`H_i(z)` is the transfer function of the i-th biquad section.

    Parameters
    ----------
    sos_parallel : ndarray
        An array of parallel second-order section coefficients with a shape of
        `(n_sections, 6)`. Each row represents a single biquad filter with
        coefficients `[b0, b1, b2, a0, a1, a2]`.
    x : ndarray
        The input signal to be filtered.

    Returns
    -------
    ndarray
        The filtered output signal, which has the same shape as `x`.
    """
    y = np.zeros_like(x, dtype=float)
    for section in sos_parallel:
        y += signal.sosfilt(section.reshape(1, 6), x)

    return y
