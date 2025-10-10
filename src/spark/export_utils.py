# Copyright (c) 2025 Colahall, LLC <about@colahall.io>
# SPDX-License-Identifier: GPL-3.0-or-later
"""Export utilities"""

import numpy as np
import subprocess
import shutil

# A mapping from NumPy data types to their C-language equivalents,
# including the C type name and a Python format string specifier suitable
# for printing a value of that type.

_C_DTYPE_INFO = {
    np.complex128: dict(ctype="complex double", fmt="CMPLX({:.17g}, {:.17g})"),
    np.complex64: dict(ctype="complex float", fmt="CMPLXF({:.8f}f, {:.8f}f)"),
    np.float32: dict(ctype="float", fmt="{:.8f}f"),
    np.float64: dict(ctype="double", fmt="{:.17g}"),
    np.int8: dict(ctype="int8_t", fmt="{}"),
    np.uint8: dict(ctype="uint8_t", fmt="{}"),
    np.int16: dict(ctype="int16_t", fmt="{}"),
    np.uint16: dict(ctype="uint16_t", fmt="{}"),
    np.int32: dict(ctype="int32_t", fmt="{}"),
    np.uint32: dict(ctype="uint32_t", fmt="{}"),
    np.int64: dict(ctype="int64_t", fmt="{}LL"),
    np.uint64: dict(ctype="uint64_t", fmt="{}ULL"),
    np.bool_: dict(ctype="bool", fmt="{}"),
}


def _dtype_info(arr: np.ndarray):
    """
    Retrieves C-language type and formatting information for a NumPy array.

    This function serves as a bridge between NumPy's type system and the C
    language, allowing for the automatic generation of C code that correctly
    represents the data from a NumPy array.

    Parameters
    ----------
    arr : numpy.ndarray
        The input array whose data type will be inspected.

    Returns
    -------
    dict
        A dictionary containing the C type as a string (e.g., "int32_t",
        "double") and a Python format specifier for printing values of
        that type.

    Raises
    ------
    TypeError
        If the data type of the input array is not supported by the
        `_C_DTYPE_INFO` mapping.
    """
    key = arr.dtype.type
    if key not in _C_DTYPE_INFO:
        raise TypeError(f"Unsupported ndarray dtype for C export: {arr.dtype}")
    return _C_DTYPE_INFO[key]


def format_scalar(val, fmt: str):
    """
    Formats a Python or NumPy scalar into a C99-compatible string literal.

    This function intelligently converts various scalar types into their correct
    C-language string representations, applying specific formatting rules for
    floats, integers, booleans, and complex numbers to ensure syntactical
    correctness.

    - **Floats**: Formatted using the provided `fmt` string. Values with very
      large or small magnitudes are automatically converted to scientific
      notation for readability. A 'f' suffix is appended for `float` types.
    - **Integers**: Converted to a standard decimal string representation. The
      `fmt` string is used to append suffixes like 'LL' or 'ULL' for 64-bit types.
    - **Booleans**: Converted to C's `true` or `false` keywords.
    - **Complex**: Formatted using `fmt`, which should be a macro like
      `CMPLXF(real, imag)` that is valid in C.

    Parameters
    ----------
    val : object
        The scalar value to be formatted (e.g., a Python int, float, bool, or a
        NumPy numeric type).
    fmt : str
        The format string specifier to use, primarily for float and complex
        types. This is typically sourced from the `_C_DTYPE_INFO` dictionary.

    Returns
    -------
    str
        A string containing the C-language literal representation of the value.

    Examples
    --------
    >>> format_scalar(np.float32(12.34), "{:.8f}f")
    '12.34000000f'

    >>> format_scalar(np.float32(0.0000001), "{:.8f}f")
    '1.00000000e-07f'

    >>> format_scalar(np.int64(99), "{}LL")
    '99LL'

    >>> format_scalar(np.bool_(True), "{}")
    'true'

    >>> format_scalar(np.complex64(1+2j), "CMPLXF({:.8f}f, {:.8f}f)")
    'CMPLXF(1.00000000f, 2.00000000f)'
    """
    # Ensure ints are printed as plain integers; floats via format spec
    if isinstance(val, (np.floating, float, np.float32, np.float64)):
        v = float(val)
        # Use scientific when tiny/huge for readability
        s = (
            f"{v:.8e}"
            if (abs(v) != 0 and (abs(v) < 1e-6 or abs(v) > 1e8))
            else fmt.format(v)
        )
        # keep the 'f' suffix if fmt includes it (float32)
        if fmt.endswith("f") and not s.endswith("f"):
            if "e" in s or "E" in s:
                # keep exponent formatting but add 'f' without breaking the token
                # e.g., 1.23400000e-03 -> 1.23400000e-03f
                s = s + "f"
        return s
    elif isinstance(val, (np.integer, int, np.bool_)):
        if isinstance(val, np.bool_):
            return "true" if bool(val) else "false"
        return str(int(val))
    elif isinstance(val, (np.complex64, np.complex128)):
        return fmt.format(val.real, val.imag)
    else:
        return fmt.format(val)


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
    if not shutil.which("clang-format"):
        print("Warning: clang-format not found. C code will not be formatted.")
        return code

    result = subprocess.run(
        ["clang-format", f"--style={style}"],
        input=code,
        capture_output=True,
        text=True,
    )

    return result.stdout if result.returncode == 0 else code


def _infer_float_kind(v) -> str:
    """Infers the C-style floating-point type name from a Python value.

    Parameters
    ----------
    v : object
        The scalar value to inspect, which can be a Python float or a
        NumPy float32/float64.

    Returns
    -------
    str
        The corresponding C-style type name, either 'float' or 'double'.
    """
    # Decide "float" vs "double" without exposing dtype tables.
    if isinstance(v, np.float64):
        return "double"
    if isinstance(v, np.float32):
        return "float"
    # Python float defaults to double precision, but embedded often prefers float.
    # Choose what you want as default; keeping "float" here.
    return "float"


def format_numeric_literal(v) -> str:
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
    >>> format_numeric_literal(True)
    'true'
    >>> format_numeric_literal(123)
    '123'
    >>> format_numeric_literal(np.float32(1.5))
    '1.50000000f'
    >>> format_numeric_literal(3.14159)
    '3.14159000f'
    """
    # Scalar literal for struct fields (not for #define macros).
    if isinstance(v, (np.bool_, bool)):
        return "true" if v else "false"
    if isinstance(v, (np.integer, int)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        kind = _infer_float_kind(v)
        if kind == "double":
            fmt = _C_DTYPE_INFO[np.float64]["fmt"]  # e.g., "{:.17g}"
        else:  # "float"
            fmt = _C_DTYPE_INFO[np.float32]["fmt"]  # e.g., "{:.8f}f"
        return format_scalar(float(v), fmt)
    raise TypeError(f"Unsupported numeric literal type: {type(v)}")


def format_c_array(
    arr: np.ndarray,
    *,
    static: bool = True,
    const: bool = False,
    align: int | None = None,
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
    info = _dtype_info(arr)
    ctype = info["ctype"]
    fmt = info["fmt"]

    decl_prefix = ""
    align_attr = ""

    if static:
        decl_prefix = "static "
    if const:
        decl_prefix += "const "
    if align:
        align_attr = f" SPARK_MEM_ALIGN({align})"

    dims = list(arr.shape)
    if arr.ndim == 0:
        dims = [1]

    # Emit initializer flattened row-major but keep pretty printing per row for 2D
    if arr.ndim <= 1:
        values = ", ".join(format_scalar(v, fmt) for v in arr.ravel())
        decl = f"{decl_prefix}{ctype}{align_attr} {name}[{arr.size}] = {{ {values} }};"
    elif arr.ndim == 2:
        rows, cols = arr.shape
        row_strs = []
        for r in range(rows):
            vals = ", ".join(format_scalar(v, fmt) for v in arr[r])
            row_strs.append(f"{{ {vals} }}")
        values = ",\n  ".join(row_strs)
        decl = f"{decl_prefix}{ctype}{align_attr} {name}[{rows}][{cols}] = {{\n  {values}\n}};"
    else:
        raise ValueError(
            f"Only 1D/2D arrays supported in generator; got ndim={arr.ndim}"
        )

    return decl, ctype, dims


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
    if isinstance(v, (np.float32, np.float16)):
        return "float"
    if isinstance(v, (float, np.floating)):
        return "double"
    if isinstance(v, (np.bool_, bool)):
        return "bool"
    if isinstance(v, (np.integer, int)):
        return "int32_t"
    raise TypeError(f"Unsupported scalar buffer type: {type(v)}")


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
    lit = format_scalar(
        v,
        (
            _C_DTYPE_INFO[np.float32]["fmt"]
            if isinstance(v, (float, np.floating))
            else "{}"
        ),
    )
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
