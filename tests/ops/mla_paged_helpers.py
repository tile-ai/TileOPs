"""Case builders shared by the mla_paged tests of the op and of its H200 kernels."""

from tileops.validation.workloads.attention.mla import MLAPagedWorkload


def mla_paged_workload(
    heads, s_q, lens, page_size, dtype, cache_dtype=None, width=None, dim=576, dim_v=512, **kw
):
    width = width or max(-(-n // page_size) for n in lens)
    return MLAPagedWorkload(
        heads,
        s_q,
        dim,
        dim_v,
        lens,
        page_size,
        width,
        len(lens) * width + 3,
        dtype,
        cache_dtype,
        **kw,
    )
