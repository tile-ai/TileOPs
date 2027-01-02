"""The plugins of every pytest run under this repository, loaded once, here: the target and device
of a run, and the rules of its test suites."""

pytest_plugins = ["tileops.validation.plugin", "tests.plugin"]
