"""Validation of the kernels that serve TileOPs' ops, and the code benchmarks and tests share.

``python -m tileops.validation --target <package>`` runs the workloads of the ops a kernel
package serves, checks each result against the op's reference, and times it. A case passes only
if the package's own kernels ran it. Needs ``pip install 'tileops[validation]'``.

- ``api``: the cases of an op, and the runner that checks and times an op on one.
- ``plugin``: the pytest options and reports of a validation run. Loaded by name, never by the
  installation.
- ``workloads``: inputs, references and tolerances.
"""
