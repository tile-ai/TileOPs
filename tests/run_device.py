"""The mark of a test that places tensors on the run device."""

import pytest

from tileops.validation.workloads.device import run_device_available

# Test modules import this during collection, after the root conftest sets the run device;
# a conftest importing it would read the device before that.
requires_run_device = pytest.mark.skipif(
    not run_device_available(), reason="the run device is not available"
)
