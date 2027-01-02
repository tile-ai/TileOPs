"""Run the validation: ``python -m tileops.validation --target <package> [pytest options]``."""

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    """Validate one kernel package and return pytest's exit status."""
    parser = argparse.ArgumentParser(
        allow_abbrev=False,
        prog="python -m tileops.validation",
        description="Check the kernels of a package against the reference of every op it serves, "
        "then time them. Options not listed here go to pytest, such as -k and --junit-xml.",
    )
    parser.add_argument(
        "--target", default="builtin", help="a kernel package or target (default: the built-in one)"
    )
    parser.add_argument("--device", default="cuda", help="where the tensors go (default: cuda)")
    parser.add_argument(
        "--op",
        action="append",
        default=[],
        help="validate this op, a composite one included, instead of all the target serves; "
        "may repeat",
    )
    parser.add_argument(
        "--verify-only", action="store_true", help="check the results, time nothing"
    )
    args, rest = parser.parse_known_args(argv)
    try:
        import pytest
    except ModuleNotFoundError:
        parser.error("needs pytest: pip install 'tileops[validation]'")
    options = [f"--tileops-target={args.target}", f"--tileops-device={args.device}"]
    options += [f"--tileops-op={op}" for op in args.op]
    if args.verify_only:
        options.append("--tileops-verify")
    suite = Path(__file__).with_name("suite.py")
    # The caller's own pytest configuration and conftest files are not this suite's.
    options += ["-c", "/dev/null", f"--rootdir={suite.parent}", f"--confcutdir={suite.parent}"]
    options += ["-p", "tileops.validation.plugin", "-p", "no:cacheprovider"]
    # The report carries the measurements as properties of each case.
    options += ["-o", "junit_family=xunit1"]
    return int(pytest.main([*options, str(suite), *rest]))


if __name__ == "__main__":
    sys.exit(main())
