project('spark', 'c', 'cython',
  version: '0.1.0',
  license: 'GPL-3.0-or-later',
  meson_version: '>=0.64.0',
  default_options: ['warning_level=3'])

py_mod = import('python')
py = py_mod.find_installation(required: true, pure: false)
py_dep = py.dependency()

# Where the Python package will live inside the wheel
pkgdir = join_paths(py.get_install_dir(), 'spark')

# Build the C subproject (libspark)
libspark_sub = subproject('libspark')
libspark_dep = libspark_sub.get_variable('libspark_dep')

# --- build the single Cython extension ---
py.extension_module(
  '_libspark',
  sources: ['src/spark/_libspark.pyx'],
  dependencies: [py_dep, libspark_dep],
  install: true,
  install_dir: pkgdir,
  cython_args: ['-3'],
)

# Install files in the spark package
py.install_sources(
  [
    'src/spark/__init__.py',
    'src/spark/utils.py',
    'src/spark/block.py',
    'src/spark/filters.py',
    'src/spark/export_utils.py',
  ],
  subdir: 'spark',
  pure: false,
)

# Install the eq subpackage
py.install_sources(
  [
    'src/spark/eq/__init__.py',
    'src/spark/eq/parallel_sos.py',
  ],
  subdir: 'spark/eq',
  pure: false,
)