# Copyright (c) 2025 Colahall, LLC <about@colahall.io>
# SPDX-License-Identifier: GPL-3.0-or-later
"""Wrapper for """

from . import _libspark
from .block import Block

import numpy as np


def _reformat_sos(sos: np.ndarray) -> np.ndarray:
    """
    Reformats SciPy-style SOS coefficients to a 5-coefficient C layout.

    This function serves as an adapter between the standard 6-coefficient
    SOS format used by libraries like SciPy and a specialized 5-coefficient
    format required by a C library. It validates that `a0` is 1.0, removes
    it, and negates the `a1` and `a2` coefficients.

    Parameters
    ----------
    sos : np.ndarray
        A 2D NumPy array of second-order section coefficients, with a shape
        of ``(n_stages, 6)`` and the format ``[b0, b1, b2, 1.0, a1, a2]``.

    Returns
    -------
    np.ndarray
        A flattened 1D NumPy array containing the reformatted coefficients
        in the order ``[b0, b1, b2, -a1, -a2]`` for each stage.

    Raises
    ------
    ValueError
        If the `a0` coefficient (at index 3) of any section is not 1.0.
    """
    n_stage = sos.shape[0]
    # Extract coefficients and negate a1, a2 for the C function
    # SOS format: [b0, b1, b2, 1.0, a1, a2]
    # C expects:  [b0, b1, b2, -a1, -a2] (flattened)
    sos5 = np.zeros((n_stage, 5), dtype=np.float32)

    for i in range(n_stage):
        if not np.isclose(sos[i, 3], 1.0):
            raise ValueError("SOS format requires a0 to be 1.0")

        sos5[i] = [
            sos[i, 0],
            sos[i, 1],
            sos[i, 2],
            -sos[i, 4],
            -sos[i, 5],
        ]

    return sos5.flatten()


class SosFiltF32(Block):
    """
    A stateful block for applying a libspark SOS IIR filter.

    This class wraps the low-level ``spark_sosfilt_f32`` C function in a
    convenient, object-oriented interface. It manages the filter's state
    (coefficients and memory), allowing it to process audio streams in blocks.
    It also handles the reformatting of standard 6-coefficient SOS arrays
    into the 5-coefficient format required by the underlying C library.
    """

    def __init__(
        self, n_channels: int, sos_coeffs: np.ndarray, name: str, share_sos: bool = True
    ):
        """Initializes the SosFiltF32 filter block.

        This constructor sets up the filter's configuration, reformats the
        coefficients for the C library, allocates the state buffer, and
        registers all necessary parameters for C header file export.

        Parameters
        ----------
        n_channels : int
            The number of audio channels the filter will process.
        sos_coeffs : np.ndarray
            A 2D NumPy array of second-order section coefficients with a
            shape of ``(n_stages, 6)``. This is the standard format provided
            by libraries like ``scipy.signal``.
        name : str
            A C-identifier compliant name for this filter instance, used for
            variable names in the exported header file.
        share_sos : bool, optional
            If True (default), all channels share the same set of SOS
            coefficients. If False, each channel is filtered independently.
        """
        super().__init__(name, "spark_sosfilt_f32_t")

        # Setup Python state
        sos_coeffs = np.asarray(sos_coeffs, dtype=np.float32)
        self.n_stages = sos_coeffs.shape[0]
        self.share_sos = share_sos
        self.coeffs = _reformat_sos(sos_coeffs)

        # This is the runtime state, which can change
        self.states = np.zeros(n_channels * self.n_stages * 2, dtype=np.float32)

        # Add items to the export configuration
        self.add_config_item("coefficients", self.coeffs, is_const=True)
        # Export a zeroed buffer
        self.add_config_item("states", np.zeros_like(self.states))
        self.add_config_item("n_stages", self.n_stages)

        flags_str = (
            "SPARK_SOSFILT_SHARE_SOS"
            if self.share_sos
            else "SPARK_SOSFILT_INDEPENDENT_SOS"
        )
        self.add_config_item("spark/iir_filter.h", kind="include")
        self.add_config_item("flags", flags_str, kind="literal")
        self.add_config_item(f"CHANNELS", n_channels, kind="define")

    def run(self, input_audio: np.ndarray) -> np.ndarray:
        """Processes a block of audio through the SOS filter.

        This method applies the configured IIR filter to an input audio
        buffer and updates the filter's internal state.

        Parameters
        ----------
        input_audio : np.ndarray
            A 2D NumPy array representing the input audio, with a shape of
            (channels, frames) and a dtype of float32.

        Returns
        -------
        np.ndarray
            A new 2D NumPy array of the same shape and dtype as the input,
            containing the processed output audio.
        """
        output_audio = np.empty_like(input_audio, dtype=np.float32)
        _libspark.sosfilt_f32(
            input_audio,
            output_audio,
            self.coeffs,
            self.states,
            share_sos=self.share_sos,
        )
        return output_audio
