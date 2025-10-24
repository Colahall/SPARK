# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

import sys, os
from unittest.mock import MagicMock

sys.path.insert(0, os.path.abspath("../src"))

from spark import __version__, __author__, __copyright__

project = 'SPARK'
copyright = __copyright__
author =  __author__
release = __version__

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration
source_suffix = {
    '.rst': 'restructuredtext',
}

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",    # Google/NumPy docstrings
    "sphinx.ext.mathjax",     # Render LaTeX math in HTML
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx_rtd_theme"
]

autosummary_generate = True
autodoc_default_options = {
    "members": True,
    "inherited-members": True,
    "show-inheritance": True,
    # "undoc-members": True,      # uncomment if you want even undocumented names
    # "private-members": True,    # (_private)
}
napoleon_google_docstring = True
napoleon_numpy_docstring = True

templates_path = ['_templates']
exclude_patterns = []

# A list of modules to be mocked by autodoc.
# Create a mock object for _libspark
mock_libspark = MagicMock()
# Set the mock's version() method to return the *correct* version
mock_libspark.version.return_value = __version__
sys.modules["spark._libspark"] = mock_libspark

# Other mock imports
autodoc_mock_imports = ["_libspark", "spark._libspark"]

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = 'sphinx_rtd_theme'
html_static_path = ['_static']
