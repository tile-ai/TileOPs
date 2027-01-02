"""The target and device every pytest run under this repository uses: tests and benchmarks.

The options are the validation plugin's; both suites load it once, here.
"""

pytest_plugins = ["tileops.validation.plugin"]
