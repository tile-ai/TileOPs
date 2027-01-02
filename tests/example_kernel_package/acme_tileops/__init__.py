"""Registers the kernels of the ``acme-cuda`` package; no kernel is imported until one is asked for."""

from tileops.backend import register_kernels


def _relu_kernels():
    from acme_tileops.relu import AcmeReLU

    return {"acme_relu": AcmeReLU}


register_kernels(op="ReLUFwdOp", package="acme-cuda", load=_relu_kernels)
