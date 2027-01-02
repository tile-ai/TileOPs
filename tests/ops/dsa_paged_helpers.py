"""The manifest calls of DSAPagedFwdOp the dsa_paged tests share."""

from tileops.validation.workloads.workload_base import manifest_call


def call(**row):
    return manifest_call("DSAPagedFwdOp", {"KV": "uint8"}, DK=576, **row)


def bf16_call(**row):
    return manifest_call("DSAPagedFwdOp", {"KV": "bfloat16"}, **row)


def run(op, attn_sink):
    """The op as a function of the call's inputs, ``attn_sink`` last when the call has one."""
    if attn_sink is None:
        return op

    def run(*args):
        return op(*args[:5], attn_sink=args[5])

    return run
