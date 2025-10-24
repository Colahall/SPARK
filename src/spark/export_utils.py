# Copyright (c) 2025 Colahall, LLC <about@colahall.io>
# SPDX-License-Identifier: GPL-3.0-or-later
"""Export utilities"""

from shutil import which as _shutil_which
from subprocess import run as _subprocess_run

import numpy as np

# A mapping from NumPy data types to their C-language equivalents,
# including the C type name and a Python format string specifier suitable
# for printing a value of that type.

_C_DTYPE_INFO = {
    np.complex128: {"ctype": "complex double", "fmt": "CMPLX({:.17e}, {:.17e})"},
    np.complex64: {"ctype": "complex float", "fmt": "CMPLXF({:.8e}f, {:.8e}f)"},
    np.float32: {"ctype": "float", "fmt": "{:.8e}f"},
    np.float64: {"ctype": "double", "fmt": "{:.17e}"},
    np.int8: {"ctype": "int8_t", "fmt": "{}"},
    np.uint8: {"ctype": "uint8_t", "fmt": "{}"},
    np.int16: {"ctype": "int16_t", "fmt": "{}"},
    np.uint16: {"ctype": "uint16_t", "fmt": "{}"},
    np.int32: {"ctype": "int32_t", "fmt": "{}"},
    np.uint32: {"ctype": "uint32_t", "fmt": "{}"},
    np.int64: {"ctype": "int64_t", "fmt": "{}LL"},
    np.uint64: {"ctype": "uint64_t", "fmt": "{}ULL"},
    np.bool_: {"ctype": "bool", "fmt": "{}"},
    complex: {"ctype": "complex double", "fmt": "CMPLX({:.17e}, {:.17e})"},
    float: {"ctype": "double", "fmt": "{:17g}"},
    int: {"ctype": "int", "fmt": "{}"},
    bool: {"ctype": "bool", "fmt": "{}"},
    str: {"ctype": "char *", "fmt": '"{}"'},
}


def format_c_code(code: str, style: str = "llvm") -> str:
    """
    Formats a C code string using the `clang-format` tool.

    Parameters
    ----------
    code: str
        The string of C code to format.
    style: str
        The `clang-format` style to use (e.g., 'llvm', 'google').

    Returns
    -------
    str
        The formatted code string, or the original if `clang-format` is not found.
    """
    if not _shutil_which("clang-format"):
        print("Warning: clang-format not found. C code will not be formatted.")
        return code

    result = _subprocess_run(
        ["clang-format", f"--style={style}"],
        input=code,
        capture_output=True,
        text=True,
        check=False,
    )

    return result.stdout if result.returncode == 0 else code


def format_scalar(v) -> str:
    """
    Converts a numeric scalar into a C-style literal string.

    This function is used to generate string representations of numbers that
    can be directly used for initializing fields in a C struct. It handles
    booleans, integers, and both single- and double-precision floats.

    Parameters
    ----------
    v : object
        The input scalar value, which can be a standard Python bool, int,
        float, or a corresponding NumPy numeric type.

    Returns
    -------
    str
        A string containing the C-language literal representation of the value.

    Raises
    ------
    TypeError
        If the type of the input value is not a supported numeric type.

    Examples
    --------
    >>> format_scalar(True)
    'true'
    >>> format_scalar(123)
    '123'
    >>> format_scalar(np.float32(1.5))
    '1.50000000f'
    >>> format_scalar(3.14159)
    '3.14159000f'
    """
    # Get the format attributes
    info = _C_DTYPE_INFO.get(type(v))

    if info is None:
        raise ValueError(f"Unsupported data type, {type(v)}")

    fmt = info["fmt"]

    if isinstance(v, (np.complex128, np.complex64, complex)):
        return fmt.format(v.real, v.imag)

    return fmt.format(v)


def format_c_array(  # pylint: disable=too-many-arguments
    arr: np.ndarray,
    *,
    static: bool = True,
    const: bool = False,
    align: int | None = None,
    no_init: bool = False,
    name: str = "buf",
):
    """
    Generates a C array declaration and initializer from a NumPy array.

    This function converts a 1D or 2D NumPy array into a C-language string
    that declares and initializes a static array. It automatically infers
    the C data type and formats the array values appropriately.

    Parameters
    ----------
    arr : np.ndarray
        The input NumPy array to be converted. Must be 1D or 2D.
    static : bool, optional
        If True (default), the C declaration will include the `static` keyword.
    const : bool, optional
        If True (default is False), the declaration will include `const`.
    align : int, optional
        If provided, adds a memory alignment macro `SPARK_MEM_ALIGN(...)` to the
        declaration. Defaults to None.
    no_init: bool, optional
        If True, omits the initialization part of the declaration. Defaults to False.
    name : str, optional
        The variable name to use for the array in the C declaration, by
        default "buf".

    Returns
    -------
    decl : str
        The complete C declaration and initialization string.
    ctype : str
        The inferred C data type for the array elements (e.g., 'float').
    dims : list[int]
        A list containing the dimensions of the array.

    Raises
    ------
    ValueError
        If the input array's dimension is not 1 or 2.
    TypeError
        (Implicitly) If the array's dtype is not supported.
    """
    info = _C_DTYPE_INFO.get(arr.dtype.type)

    if info is None:
        raise ValueError("Invalid numeric type")

    decl_prefix = ""

    if static:
        decl_prefix = "static "
    if const:
        decl_prefix += "const "

    if align:
        decl_prefix = f"SPARK_MEM_ALIGN({align}) " + decl_prefix

    dims = list(arr.shape)
    if arr.ndim == 0:
        dims = [1]

    decl = ""

    if no_init:
        # Skip printing values since we're just printing the declaration
        rows_decl = f"[{arr.shape[0]}]"
        if arr.ndim == 2:
            cols_decl = f"[{arr.shape[1]}]"
        else:
            cols_decl = ""
        decl = f"{decl_prefix}{info['ctype']} {name}{rows_decl}{cols_decl};"
    elif arr.ndim <= 1:
        # Emit initializer flattened row-major but keep pretty printing per row for 2D
        values = ", ".join(format_scalar(v) for v in arr.ravel())
        decl = f"{decl_prefix}{info['ctype']} " f"{name}[{arr.size}] = {{ {values} }};"
    elif arr.ndim == 2:
        rows, cols = arr.shape
        row_strs = []
        for r in range(rows):
            vals = ", ".join(format_scalar(v) for v in arr[r])
            row_strs.append(f"{{ {vals} }}")
        values = ",\n  ".join(row_strs)
        decl = (
            f"{decl_prefix}{info['ctype']} "
            f"{name}[{rows}][{cols}] = {{\n  {values}\n}};"
        )
    else:
        raise ValueError(
            f"Only 1D/2D arrays supported in generator; got ndim={arr.ndim}"
        )

    return decl, info["ctype"], dims


def ctype_for_scalar(v):
    """Infers the C data type for a given Python or NumPy scalar value.

    This function maps common Python and NumPy numeric types to their
    most appropriate fixed-size C counterparts.

    Parameters
    ----------
    v : object
        The scalar value to inspect. Supported types include bool, int,
        float, and their NumPy equivalents (e.g., np.bool_, np.int32,
        np.float64).

    Returns
    -------
    str
        The name of the corresponding C data type as a string, such as
        'float', 'double', 'bool', or 'int32_t'.

    Raises
    ------
    TypeError
        If the type of the input value is not a supported scalar type.
    """
    info = _C_DTYPE_INFO.get(type(v))
    if info is None:
        raise TypeError(f"Unsupported scalar data type: {type(v)}")
    return info["ctype"]


def format_c_scalar_decl(name: str, v, is_const: bool) -> str:
    """
    Creates a complete C declaration for a static scalar variable.

    This function generates a full line of C code to declare and initialize
    a static variable, inferring the correct C type and formatting the literal
    value automatically.

    Parameters
    ----------
    name : str
        The variable name to use in the C declaration.
    v : object
        The scalar value for initialization (e.g., int, float, bool).
    is_const : bool
        If True, the declaration will include the `const` keyword.

    Returns
    -------
    str
        The complete C declaration and initialization string for the scalar.
    """
    ctype = ctype_for_scalar(v)
    qual = "static const " if is_const else "static "
    lit = format_scalar(v)
    return f"{qual}{ctype} {name} = {lit};"


def emit_includes(includes: set[str]) -> list[str]:
    """
    Generates a list of C #include directives from a set of file names.

    Parameters
    ----------
    includes : set[str]
        A set of header file names to be included (e.g., {"spark/block.h", "stdint.h"}).

    Returns
    -------
    list[str]
        A sorted list of C `#include` directive strings.
    """
    lines = []
    for inc in sorted(includes):
        lines.append(f'#include "{inc}"')
    return lines
