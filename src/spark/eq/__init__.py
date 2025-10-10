# SPDX-License-Identifier: GPL-3.0-or-later
"""
SPARK: Signal Processing Algorithms, Routines, and Kernels

A collection of tools for audio signal processing, including
equalization and filter design utilities.

Modules
-------
parallel_sos    : Convert to parallel SOS (Second-Order Sections)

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

__author__ = "Ayan Shafqat <ashafq@colahall.io>"
__license__ = "GPL-3.0-or-later"
__copyright__ = "(c) Copyright 2025, Colahall, LLC. All rights reserved"

from .parallel_sos import sos2rpk, rpk2sos, sos_cascade_to_parallel, psosfilt

__all__ = ["sos2rpk", "rpk2sos", "sos_cascade_to_parallel", "psosfilt"]
