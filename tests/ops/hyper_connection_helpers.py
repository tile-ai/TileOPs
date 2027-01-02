"""Case builders shared by the hyper_connection tests of the op and of its H200 kernels."""

import torch

from tileops.backend._dispatch import device_facts_of
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.workload_base import manifest_call

DSV4 = {
    "rms_eps": 1e-6,
    "hc_pre_eps": 1e-6,
    "hc_sinkhorn_eps": 1e-6,
    "hc_post_mult_value": 2.0,
    "sinkhorn_repeat": 20,
}


def hyper_connection_call(leading, params, c=4096, n=4):
    return manifest_call("HyperConnectionPreFwdOp", S=leading, n=n, C=c, **params)


def head_tokens(program: str) -> int:
    """A token count reaching *program* on the run device, whose SM count picks it: tokens a
    CTA held in registers, or streamed. Above one token, the last CTA holds one token."""
    sms = device_facts_of(torch.device(run_device())).sm_count
    return {
        "resident-1": 1,
        "resident-2": 2 * sms - 1,
        "streamed-2": 4 * sms + 1,
        "streamed-4": 4 * (5 * sms // 4 + 1) + 1,
    }[program]


def seam_call(leading, mix="float32", c=4096, n=4, **params):
    params = {**DSV4, "norm_eps": 1e-6, **params}
    return manifest_call("HyperConnectionPostPreFwdOp", {"M": mix}, S=leading, n=n, C=c, **params)
