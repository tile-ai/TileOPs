"""Elementwise kernels, one module per category.

Each module is named after the ``_ops/elementwise`` module holding the ops it serves.
The templates every kernel here is built from are in ``_base``; the dtype helpers
they share are in ``_dtype``."""
