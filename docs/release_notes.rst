Release Notes
+++++++++++++

All releases are available on `PyPI <https://pypi.org/project/basicpy/#history>`_.
For the full list of changes, see the `GitHub releases <https://github.com/peng-lab/BaSiCPy/releases>`_.

2.0.0 (Mar. 9, 2026)
--------------------

This release introduces the PyTorch backend as the primary implementation. This is the recommended version of BaSiCPy.

- PyTorch backend replacing the previous JAX implementation
- Improved command-line interface
- Compatibility with Pydantic v2
- Updated packaging and installation
- Performance improvements

The earlier JAX-based versions (1.x) are no longer maintained, but remain available via ``pip install "basicpy<2.0.0"``.

1.2.0 (Apr. 22, 2024)
---------------------

Last JAX-based release.

- Automatic segmentation of foreground objects
- ``frames`` argument in ``transform``
- Updated metrics and autotune parameters
- Baseline is now included when saving and loading models
- Migration to Pydantic v2
- JAX and SciPy version constraints, and installation guide for Mac (M1) and Windows

1.1.0 (May 5, 2023)
-------------------

- Automatic parameter tuning (autotune)
- Removed the upper JAX version limit
- Documentation for the channel dimension, and updated installation guide

1.0.1 (Dec. 1, 2022)
--------------------

- Beta release
- Updated coefficient definitions, configuration names and DCT tools
- Improved convergence warnings and logging (default log level set to warning)
- Updated documentation

1.0.0 (Aug. 3, 2022)
--------------------

- First stable release on PyPI
