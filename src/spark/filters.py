# Copyright (c) 2025 Colahall, LLC <about@colahall.io>
# SPDX-License-Identifier: GPL-3.0-or-later
"""Wrapper for the C library"""

from typing import Tuple
from . import _libspark
from .block import Block

import numpy as np
from numpy.typing import NDArray





class SosFiltF32(Block):
    """
    A stateful block for applying a libspark SOS IIR filter.

    This class wraps the low-level ``spark_sosfilt_f32`` C function in a
    convenient, object-oriented interface. It manages the filter's state
    (coefficients and memory), allowing it to process audio streams in blocks.
    It also handles the reformatting of standard 6-coefficient SOS arrays
    into the 5-coefficient format required by the underlying C library.
    """

    @staticmethod
    def _reformat_sos(sos: NDArray[np.float32]) -> NDArray[np.float32]:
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

    def __init__(
        self,
        n_channels: int,
        sos_coeffs: np.ndarray,
        *,
        name: str = "",
        share_sos: bool = True,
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
        name : str, optional
            A C-identifier compliant name for this filter instance, used for
            variable names in the exported header file.
        share_sos : bool, optional
            If True (default), all channels share the same set of SOS
            coefficients. If False, each channel is filtered independently.
        """
        super().__init__("spark_sosfilt_f32_t", name=name)

        # Setup Python state
        sos_coeffs = np.asarray(sos_coeffs, dtype=np.float32)
        self.n_stages = sos_coeffs.shape[0]
        self.share_sos = share_sos
        self.coeffs = self._reformat_sos(sos_coeffs)
        self.n_channels = n_channels

        # This is the runtime state, which can change
        self.states = np.zeros(n_channels * self.n_stages * 2, dtype=np.float32)

        # Add items to the export configuration
        self.add_config_item("coefficients", self.coeffs, is_const=True)
        # Export a zeroed buffer
        self.add_config_item("states", np.zeros_like(self.states), no_init=True)
        self.add_config_item("n_stages", self.n_stages)
        self.add_config_item("scratch", "NULL", kind="literal")

        flags_str = (
            "SPARK_SOSFILT_SHARE_SOS"
            if self.share_sos
            else "SPARK_SOSFILT_INDEPENDENT_SOS"
        )

        self.add_config_item("spark/iir_filter.h", kind="include")
        self.add_config_item("flags", flags_str, kind="literal")
        self.add_config_item("CHANNELS", n_channels, kind="define")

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
        n_channel, _ = input_audio.shape

        if n_channel != self.n_channels:
            raise ValueError(
                "Input audio must have the same number of channels as the block"
            )

        output_audio = np.empty_like(input_audio, dtype=np.float32)
        _libspark.sosfilt_f32(
            input_audio,
            output_audio,
            self.coeffs,
            self.states,
            share_sos=self.share_sos,
        )
        return output_audio


class SosFiltSimdF32(Block):
    """
    A stateful block for applying a libspark SOS IIR filter with SIMD.

    This class is an optimized version of :class:`SosFiltF32` designed
    for high performance by leveraging SIMD (Single Instruction, Multiple Data)
    operations. It requires a specific, interleaved layout for its
    coefficients and pads the channel count to be a multiple of the
    SIMD width (LANES).

    It supports both a single shared coefficient set and unique coefficients
    per channel by normalizing the input into a SIMD-compatible format.
    The class automatically handles the complex coefficient reformatting,
    channel padding, and state management required by the underlying
    ``spark_sosfilt_simd_f32`` C function.
    """

    LANES = 4  # SIMD lanes for float32

    def __init__(  # pylint: disable=too-many-arguments
        self,
        sos_coeffs: np.ndarray | Tuple[np.ndarray, ...],
        *,
        name: str = "",
        channels: int | None = None,
        block_size: int = 256,
    ):
        """Initializes the SosFiltSimdF32 filter block.

        This constructor performs significant setup:
        1. Normalizes `sos_coeffs` (tuple or single array) into a list of
           SOS arrays, one per channel.
        2. Pads the number of stages (S) with identity filters to be
           uniform across all channels.
        3. Pads the number of channels with silent filters to be a
           multiple of `LANES`.
        4. Reformats the coefficients into the SIMD-specific layout.
        5. Allocates state and scratch buffers.
        6. Registers parameters for C header file export.

        Parameters
        ----------
        sos_coeffs : np.ndarray or tuple[np.ndarray, ...]
            The second-order section coefficients.
            - If `np.ndarray`: A single (S, 6) array, which will be
              replicated across all processing channels.
            - If `tuple`: A tuple of (S, 6) arrays, one for each channel.
              The number of stages (S) can vary; they will be padded
              with identity filters to match the maximum S.
        name : str, optional
            A C-identifier compliant name for this instance.
        share_sos : bool, optional
            Used to set the `SPARK_SOSFILT_SHARE_SOS` flag for C header
            export. Note: The runtime C function is always called with
            independent (non-shared) SOS behavior after normalization.
            Default is True.
        channels : int, optional
            The number of channels.
            - If `sos_coeffs` is a tuple, this is inferred and must match.
            - If `sos_coeffs` is an array, this specifies how many
              channels to replicate it for (default is 1).
        block_size : int, optional
            The expected block size (number of frames) for processing. Used
            to pre-allocate the scratch buffer. Default is 256.

        Raises
        ------
        ValueError
            If `sos_coeffs` has an invalid shape, `a0` coefficients are
            not 1.0, or `channels` mismatches the `sos_coeffs` tuple.
        """
        super().__init__("spark_sosfilt_f32_t", name=name)

        # Normalize inputs
        if isinstance(sos_coeffs, tuple):
            # Per-channel SOS provided
            sos_list = [np.asarray(s, dtype=np.float32) for s in sos_coeffs]
            for i, s in enumerate(sos_list):
                if s.ndim != 2 or s.shape[1] != 6:
                    raise ValueError(f"sos[{i}] must have shape (S,6)")
                if not np.allclose(s[:, 3], 1.0, atol=1e-7):
                    raise ValueError(f"sos[{i}] requires a0 == 1.0")

            ch_inferred = len(sos_list)
            if channels is None:
                channels = ch_inferred
            elif channels != ch_inferred:
                raise ValueError("channels does not match length of sos_coeffs tuple")

            # All channels must have same S; pad with zero rows to max S
            S_max = max(s.shape[0] for s in sos_list)

            def pad_sos(s):
                if s.shape[0] == S_max:
                    return s
                pad = np.zeros((S_max - s.shape[0], 6), dtype=np.float32)
                pad[:, 0] = 1.0  # b0=1 for padded rows
                pad[:, 3] = 1.0  # a0=1 for padded rows
                return np.vstack([s, pad])

            sos_list = [pad_sos(s) for s in sos_list]

        else:
            # Single SOS replicated across channels (your requested behavior)
            s = np.asarray(sos_coeffs, dtype=np.float32)
            if s.ndim != 2 or s.shape[1] != 6:
                raise ValueError("sos_coeffs must have shape (S,6)")
            if not np.allclose(s[:, 3], 1.0, atol=1e-7):
                raise ValueError("sos requires a0 == 1.0")
            if channels is None:
                channels = 1
            sos_list = [s] * channels
            S_max = s.shape[0]

        # SIMD channel padding
        channels_simd = self._calc_simd_padding(channels)

        # Pad extra channels with silent zero sections (same S)
        if len(sos_list) < channels_simd:
            pad = np.zeros((S_max, 6), dtype=np.float32)
            pad[:, 3] = 1.0  # a0=1 for padded rows
            sos_list.extend([pad] * (channels_simd - len(sos_list)))

        print("sos_list length:", len(sos_list))
        print("sos_list shapes:", [s.shape for s in sos_list])

        self.n_channels = channels_simd
        self.n_stages = S_max
        self.share_sos = False
        self.coeffs = self._format_to_simd_sos(sos_list)

        # states: (channels_simd * n_stages * 2)
        self.states = np.ascontiguousarray(
            np.zeros(self.n_channels * self.n_stages * 2, dtype=np.float32)
        )

        # scratch: lanes * block_size
        self.scratch = np.ascontiguousarray(
            np.zeros(self.LANES * block_size, dtype=np.float32)
        )

        # Add items to the export configuration
        self.add_config_item("coefficients", self.coeffs, is_const=True)
        self.add_config_item("states", np.zeros_like(self.states), no_init=True)
        self.add_config_item("n_stages", self.n_stages)
        self.add_config_item("scratch", self.scratch, no_init=True)

        flags_str = (
            "SPARK_SOSFILT_SHARE_SOS"
            if self.share_sos
            else "SPARK_SOSFILT_INDEPENDENT_SOS"
        )

        self.add_config_item("spark/iir_filter.h", kind="include")
        self.add_config_item("flags", flags_str, kind="literal")
        self.add_config_item("CHANNELS", channels, kind="define")

    @staticmethod
    def _calc_simd_padding(n: int) -> int:
        """Calculates the padded size for a given number.

        Rounds `n` up to the nearest multiple of `LANES`.

        Parameters
        ----------
        n : int
            The original number (e.g., number of channels).

        Returns
        -------
        int
            The value of `n` rounded up to the nearest multiple of `LANES`.
        """
        LANES = SosFiltSimdF32.LANES
        return np.ceil(n / LANES).astype(int) * LANES

    @staticmethod
    def _format_to_simd_sos(sos_list: list[NDArray[np.float32]]) -> NDArray[np.float32]:
        """
        Formats a list of SOS arrays into a SIMD-packed coefficient buffer.

        This function performs a complex re-ordering of coefficients to match
        the layout expected by the C SIMD function. It groups channels into
        blocks of size `LANES`, and then interleaves the coefficients *by
        coefficient type* across the channels in that block.

        The final layout is "group-major", where a group is `LANES` channels.
        Within each group, it is "stage-major". Within each stage, it is
        "coefficient-major", with coefficients interleaved by SIMD lane.

        Example (LANES=4):
        [
          // Group 0 (Channels 0-3)
          // Stage 0
          b0(ch0), b0(ch1), b0(ch2), b0(ch3),
          b1(ch0), b1(ch1), b1(ch2), b1(ch3),
          b2(ch0), b2(ch1), b2(ch2), b2(ch3),
          -a1(ch0), -a1(ch1), -a1(ch2), -a1(ch3),
          -a2(ch0), -a2(ch1), -a2(ch2), -a2(ch3),
          // Stage 1
          b0(ch0), b0(ch1), b0(ch2), b0(ch3),
          ...
          // Group 1 (Channels 4-7)
          // Stage 0
          ...
        ]

        Parameters
        ----------
        sos_list : list of np.ndarray
            A list of (S, 6) coefficient arrays, one for each channel.
            All arrays must have the same number of stages (S).
            The total number of channels must be a multiple of `LANES`.

        Returns
        -------
        np.ndarray
            A 1D, C-contiguous array of the interleaved float32 coefficients.
        """
        LANES = SosFiltSimdF32.LANES

        n_channels = len(sos_list)
        n_stages = sos_list[0].shape[0]

        assert n_channels % LANES == 0

        # Build per-group streams and concatenate groups
        blocks = []

        # Take each row of each sos and pack into SIMD blocks
        for g in range(0, n_stages, LANES):
            # List of length lanes: try saying that three times very fast!
            group = sos_list[g : g + LANES]
            # Stack as (lanes, S, 6): ch-major
            stk = np.stack(group, axis=0).astype(np.float32)
            # split coeffs
            b0 = stk[:, :, 0].T  # (S, lanes)
            b1 = stk[:, :, 1].T
            b2 = stk[:, :, 2].T
            a1 = -stk[:, :, 4].T
            a2 = -stk[:, :, 5].T
            # interleave per stage: [b0(4), b1(4), b2(4), -a1(4), -a2(4)]
            grp = np.concatenate([b0, b1, b2, a1, a2], axis=1)  # shape (S, 5*lanes)

            blocks.append(grp.reshape(-1))  # flatten stage-major

        coeffs = np.concatenate(blocks).astype(np.float32)

        return coeffs

    def run(self, input_audio: np.ndarray) -> np.ndarray:
        """Processes a block of audio through the SOS filter.

        This method applies the configured IIR filter to an input audio
        buffer and updates the filter's internal state.

        Parameters
        ----------
        input_audio : np.ndarray
            A 2D NumPy array representing the input audio, with a shape of
            (channels, frames) and a dtype of float32. The number of
            channels must match the *padded* channel count.

        Returns
        -------
        np.ndarray
            A new 2D NumPy array of the same shape and dtype as the input,
            containing the processed output audio.
        """
        n_channel, n_samples = input_audio.shape

        # Ensure scratch buffer is large enough
        if n_samples >= self.scratch.shape[0] // 4:
            self.scratch = np.zeros(n_samples * 4, dtype=np.float32)

        if n_channel != self.n_channels:
            raise ValueError(
                "Input audio must have the same number of channels as the block"
            )

        output_audio = np.empty_like(input_audio, dtype=np.float32)

        _libspark.sosfilt_simd_f32(
            input_audio,
            output_audio,
            self.coeffs,
            self.states,
            self.scratch,
            share_sos=self.share_sos,
        )

        return output_audio
