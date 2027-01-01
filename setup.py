"""The dependencies of ``tileops``; everything else is in pyproject.toml."""

from setuptools import setup
from setuptools_scm import get_version

version = get_version(relative_to=__file__, fallback_version="0.0.0", dist_name="tileops")
setup(
    install_requires=[
        # The kernels are released with tileops, and read its internals.
        f"tileops-nvidia-h200=={version}",
        # What .github/workflows/release.yml verifies on an SM90 device, from official PyPI, on
        # Python 3.12 and 3.13. Widening a pin means verifying it there first.
        "torch>=2.14.0,<2.16.0",
        "tilelang==0.1.16",
        "pyyaml>=6.0.1,<7",
    ]
)
