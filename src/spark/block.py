# Copyright (c) 2025 Colahall, LLC <about@colahall.io>
# SPDX-License-Identifier: GPL-3.0-or-later
"""Abstract base class to integrate with libspark"""

from abc import ABC, abstractmethod
from typing import Any
import uuid

import numpy as np

from .export_utils import (
    format_c_code as _format_c_code,
    format_c_array as _format_c_array,
    emit_includes as _emit_includes,
    format_c_scalar_decl as _format_c_scalar_decl,
    format_scalar as _format_scalar,
)

from . import __version__
from . import _libspark

# Check version compatibility
if __version__ != _libspark.version():
    raise RuntimeError(
        f"SPARK and libspark have different versions. "
        f"(SPARK {__version__}, libspark {_libspark.version()})"
    )

__all__ = ["Block"]


def generate_unique_variable_name(prefix="v"):
    """
    Generate a guaranteed unique C-compatible variable name using base62 encoding.
    Uses ~22 characters instead of 32 for the same entropy as a UUID.
    """
    # Base62 alphabet: a-z (26) + A-Z (26) + 0-9 (10) = 62 characters
    # But we'll use lowercase only for case-insensitive uniqueness
    # So effectively base36: a-z (26) + 0-9 (10) = 36 characters
    base36_chars = "0123456789abcdefghijklmnopqrstuvwxyz"

    # Generate UUID and convert to integer (128 bits)
    uuid_int = uuid.uuid4().int

    # Convert to base36
    if uuid_int == 0:
        encoded = "0"
    else:
        encoded = ""
        while uuid_int > 0:
            uuid_int, remainder = divmod(uuid_int, 36)
            encoded = base36_chars[remainder] + encoded

    return f"{prefix}{encoded}"


class Block(ABC):
    """
    An abstract base class that provides an intelligent, declarative
    system for exporting C header configurations.
    """

    def __init__(self, ctype: str, name: str = ""):
        """
        Initialize the Block instance with a given name and data type.

        Parameters
        ----------

        name : str
            The name of the block.
        ctype: str
            The type of the block as defined in libspark library
        """
        if not name:
            name = generate_unique_variable_name()

        if not name.isidentifier():
            raise ValueError(f"'{name}' is not a valid C identifier.")

        if not ctype.isidentifier():
            raise ValueError(f"'{name}' is not a valid C type.")

        # Metadata about the instance
        self.name = name
        self.ctype = ctype

        # This spec will store a structured description of all config items.
        self._config_spec = {}

    @abstractmethod
    def run(self, input_audio: np.ndarray) -> np.ndarray:
        """Processes a block of audio through the configured block.

        This abstract method must be implemented by all subclasses. It should
        take a multi-channel audio buffer as input and return a new buffer
        of the same shape containing the processed audio.

        Parameters
        ----------
        input_audio : np.ndarray
            A NumPy array representing the input audio, with a shape of
            (channels, frames).

        Returns
        -------
        np.ndarray
            A new NumPy array of the same shape as the input, containing
            the processed output audio.
        """

    def add_config_item(
        self,
        name: str,
        value: Any | None = None,
        *,
        kind: str = "member",
        is_const: bool = False,
        no_init: bool = False,
        align: int | None = None,
    ):
        """
        Add a config item to the block.

        Parameters
        ----------
        name : str
            Name of the config item.

        value : Any
            The actual value to be registered for export.

        kind : str
            Specifies how the item is treated in the generated C code.

            - "member"  (default): goes into the struct initializer.
                * scalar: inline literal
                * ndarray: emit a buffer '{instance}_{name}_buffer'
                           and assign the member to that symbol
            - "define"  : emit a `#define MACRO`
            - "literal" : drop a literal token directly into the struct initializer
            - "buffer"  : create a standalone static buffer in the header file
            - "include" : add a header include (e.g., "spark/iir_filter.h")

            For ndarrays, dtype and shape are captured; 'align' applies to emitted buffers.

        is_const : bool
            If True, the buffer or member array will be marked `const` in the generated C code.

        align : Optional[int]
            Alignment value (in bytes) for emitted static buffers.

        no_init : Optional[bool]
            If True, the emitted buffer declaration will omit initialization.
        """

        # Handle include cases, which does not require a value
        if kind == "include":
            self._config_spec[name] = {"value": name, "kind": kind}
            return

        spec = {"value": value, "kind": kind, "no_init": no_init}

        if isinstance(value, np.ndarray):
            spec.update(
                {
                    "vtype": "ndarray",
                    "is_const": is_const,
                    "align": align,
                    "dtype": str(value.dtype),
                    "shape": tuple(int(s) for s in value.shape),
                }
            )
        elif isinstance(value, (bool, np.integer, int, np.bool_, float)):
            spec["vtype"] = "scalar"
        elif kind in ("literal", "include"):
            spec["vtype"] = "literal"
        elif kind == "buffer":
            # A static buffer (like coefficient tables shared by multiple structs)
            spec["vtype"] = "ndarray" if isinstance(value, np.ndarray) else "scalar"
            spec["is_const"] = is_const
            spec["align"] = align
        else:
            raise TypeError(f"Unsupported type for config item '{name}': {type(value)}")

        self._config_spec[name] = spec

    def export(self, filename: str):
        """
        Generate a C header file representing this Block's configuration.

        This method takes all config items registered through `add_config_item`
        and generates a corresponding `.h` file containing:

        - `#include` directives for required headers
        - `#define` macros for scalar constants
        - Static `float[]` (or other) buffers for ndarray fields
        - A pre-configured struct initializer of type `self.ctype`

        Parameters
        ----------
        filename : str
            Output path for the generated header file.
        """

        # Buckets
        sections = {"defines": [], "buffers": [], "configs": []}

        # Base includes; users can add more via kind="include"
        includes = {"spark/block.h", "spark/version.h"}

        # Fold in explicit "include" items (strings or iterables)
        for key, spec in sorted(self._config_spec.items(), key=lambda kv: kv[0]):
            if spec["kind"] == "include":
                val = spec["value"]
                if isinstance(val, (list, tuple, set)):
                    includes.update(str(x) for x in val)
                else:
                    includes.add(str(val))

        # Define macros
        for key, spec in sorted(self._config_spec.items(), key=lambda kv: kv[0]):
            if spec["kind"] == "define":
                v = spec["value"]
                if isinstance(v, (np.bool_, bool)):
                    macro_val = "1" if v else "0"
                elif isinstance(v, (np.integer, int)):
                    macro_val = str(int(v))
                else:
                    raise TypeError(f"define '{key}' must be int/bool")
                sections["defines"].append(
                    f"#define {self.name.upper()}_{key.upper()} ({macro_val})"
                )

        # Buffers:
        #   Implicit member arrays: {instance}_{member}_buffer
        for key, spec in sorted(self._config_spec.items(), key=lambda kv: kv[0]):
            if spec["kind"] == "member" and spec.get("vtype") == "ndarray":
                arr = np.asarray(spec["value"])
                buf_name = f"{self.name}_{key}_buffer"
                decl, *_ = _format_c_array(
                    arr=arr,
                    const=bool(spec.get("is_const", False)),
                    align=spec.get("align", None),
                    name=buf_name,
                    no_init=spec.get("no_init", False),
                )
                sections["buffers"].append(decl)

        #   Explicit standalone "buffer" items: {instance}_{name}
        for key, spec in sorted(self._config_spec.items(), key=lambda kv: kv[0]):
            if spec["kind"] == "buffer":
                buf_name = f"{self.name}_{key}"
                if spec.get("vtype") == "ndarray":
                    arr = np.asarray(spec["value"])
                    decl, *_ = _format_c_array(
                        arr=arr,
                        const=bool(spec.get("is_const", False)),
                        align=spec.get("align", None),
                        name=buf_name,
                        no_init=spec.get("no_init", False),
                    )
                else:
                    # scalar buffer (rare, but supported)
                    decl = _format_c_scalar_decl(
                        buf_name, spec["value"], bool(spec.get("is_const", False))
                    )
                sections["buffers"].append(decl)

        # 3) build struct initializer from *all* member items (no map)
        field_lines = []
        field_lines.append(
            f""".header = {{ .abi_version = SPARK_ABI_VERSION,
            .struct_size = sizeof({self.ctype})
             /* Input and output needs to be configured at runtime */
             }}"""
        )

        for key, spec in sorted(self._config_spec.items(), key=lambda kv: kv[0]):
            if spec["kind"] not in ("member", "literal"):
                continue

            if spec.get("vtype") == "ndarray":
                c_value = (
                    # rule: point to the emitted buffer
                    f"{self.name}_{key}_buffer"
                )
            elif spec.get("vtype") == "scalar":
                v = spec["value"]
                c_value = _format_scalar(v)
            elif spec.get("vtype") == "literal":
                c_value = str(spec["value"])
            else:
                raise TypeError(f"Unsupported member type for '{key}'")

            field_lines.append(f".{key} = {c_value}")

        config_body = ",\n    ".join(field_lines)
        config_struct = f"""static {self.ctype} {self.name}_config = {{
            {config_body}
        }};"""
        sections["configs"].append(config_struct)

        # Sanity: ensure all strings
        for sec_name, items in sections.items():
            if not all(isinstance(x, str) for x in items):
                types = [type(x).__name__ for x in items if not isinstance(x, str)]
                raise TypeError(f"{sec_name} contains non-str items: {types}")

        # 4) write file
        header_guard = f"SPARK_AUTOGEN_{self.name.upper()}_H"
        content_lines = [
            "#pragma once",
            f"/* This file is autogenerated by SPARK {__version__} */\n"
            f"#ifndef {header_guard}",
            f"#define {header_guard}",
            "#ifdef __cplusplus",
            'extern "C" {',
            "#endif",
            "",
            "/* Includes */",
            *_emit_includes(includes),
            "",
            "/* Configuration Defines */",
            *sections["defines"],
            "",
            "/* Data Buffers */",
            *sections["buffers"],
            "",
            "/* Pre-configured Struct */",
            *sections["configs"],
            "",
            "#ifdef __cplusplus",
            '} /* extern "C" */',
            "#endif",
            f"#endif /* {header_guard} */",
        ]

        # Finally write the output to file
        with open(filename, "w", encoding="utf-8") as f:
            f.write(_format_c_code("\n".join(content_lines)))
