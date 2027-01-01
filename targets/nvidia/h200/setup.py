"""The version of ``tileops-nvidia-h200`` and its dependency; the rest is in pyproject.toml."""

from email.parser import HeaderParser
from pathlib import Path

from setuptools import setup
from setuptools_scm import get_version

metadata = Path(__file__).with_name("PKG-INFO")
if metadata.is_file():
    # An sdist, whose parent directories may belong to another repository.
    version = HeaderParser().parsestr(metadata.read_text(encoding="utf-8"))["Version"]
else:
    version = get_version(
        root="../../..",
        relative_to=__file__,
        fallback_version="0.0.0",
        dist_name="tileops-nvidia-h200",
    )
# The same release of tileops, which pins torch and TileLang.
setup(version=version, install_requires=[f"tileops=={version}"])
