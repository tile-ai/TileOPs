"""The chunked prefill shared by GDN, ungated DeltaNet and KDA: the gate cumsum, the block
solve, the chunk preparation and the scan, planned to the device's shared memory."""

import torch

from tileops._kernels.build_target import building_on
from tileops._kernels.kernel_base import CompiledProgram, Kernel
from tileops._kernels.linear_attention import chunk_programs, prepare_fast, prepare_split
from tileops._kernels.linear_attention.channel_gate import raw_gate_arguments
from tileops._kernels.linear_attention.chunk_plan import (
    CHUNK_SIZE,
    fp32_exponent_range,
    launch_plan,
    packed_offsets,
    scan_value_tile,
)
from tileops._kernels.linear_attention.chunk_solve import (
    prefill_blocksolve_A_bthd,
    prefill_blocksolve_A_bthd_tl,
    prefill_chunk_local_cumsum_bthd_tl,
)
from tileops._kernels.linear_attention.prefill_common import token_rows, token_stride


def split_prepare_enabled(call):
    """Whether a channel-gate chunk call prepares its chunks with the split SM90 launches.

    Raw gates take them on SM90, whose FP32 per-pair entries stay finite for the strong decays
    a raw gate forms. So do given gates in a dtype without FP32's exponent range, which the
    joint program would form per pair on CUDA cores. Other given gates take the joint program.
    """
    return call.arch == 90 and (call.gate_in_kernel or not fp32_exponent_range(call.dtype))


def fast_prepare(call):
    """Whether a channel-gate chunk call takes the fast SM90 preparation (``prepare_fast``) in
    place of the split launches: a raw-gate call in the fast tier whose shape the program
    serves. Given gates keep the exact tier, whose SM90 joint program forms their Gram products
    on tensor cores already. Only KDA calls carry ``precision``."""
    return (
        getattr(call, "precision", "exact") == "fast"
        and call.arch == 90
        and call.gate_in_kernel
        and prepare_fast.fast_prepare_serves(call.sequences, call.dim_k, call.dim_v, call.dtype)
    )


def referenced_form(call):
    """Whether a channel-gate call's joint chunk program takes its referenced SM90 form: the
    given gates the split launches leave to it on SM90."""
    return call.arch == 90 and not split_prepare_enabled(call)


def staged_bytes(call):
    """The shared memory the referenced form stages beside its tiles: each channel's FP32
    centre, its exponential and the last row's, one 16-byte aligned slot for the chunk's spread
    word and load barrier, and the FP32 inverse norms of the query and key rows when the call
    normalizes them."""
    if not referenced_form(call):
        return 0
    return 3 * call.dim_k * 4 + 16 + (2 * CHUNK_SIZE * 4 if call.l2norm else 0)


def chunk_refusal(call, sequences, *, staged=0, walk=False):
    """Why no shared-memory plan serves *call*'s chunk programs over *sequences*, or ``None``;
    *staged* and *walk* are ``launch_plan``'s."""
    plan = launch_plan(
        call.dim_k,
        call.dtype.itemsize,
        sequences,
        call.smem_budget,
        call.arch,
        staged_bytes=staged,
        walk=walk,
    )
    if plan is None:
        return (
            f"needs more than {call.smem_budget} bytes of shared memory for {sequences} sequences"
        )
    return None


def launch_programs(
    config,
    call,
    gate_mode,
    num_sequences,
    initial_state,
    offsets_dtype,
    split_output=False,
    strides=None,
):
    """The programs one chunked prefill launch runs: the gate cumsum, the block solve, the
    chunk preparation and the scan, ``None`` for a pass the gate mode skips.

    A ``Kernel.program`` build: *config* is unread, and the rest are the launch's facts.
    *strides*, for the split SM90 preparation only, holds the elements between two tokens
    of ``q``, ``k``, ``v``, ``g`` and ``beta``, each ``None`` where that tensor is packed;
    ``None`` where all five are.
    """
    total = call.batch * call.seq_len
    dtype = Kernel.dtype_to_str(call.dtype)
    gate = solve = None
    if gate_mode == "head":
        # Accumulates a head gate within each chunk.
        gate = CompiledProgram(
            prefill_chunk_local_cumsum_bthd_tl(
                total,
                call.num_sequences,
                call.value_heads,
                dtype,
                "int64",
                call.gate_in_kernel,
            )
        )
    if gate_mode != "channel":
        # Forms each chunk's inverse ahead of a head-gate or ungated scan.
        solve = CompiledProgram(
            prefill_blocksolve_A_bthd_tl(
                total,
                num_sequences,
                call.value_heads,
                call.heads,
                call.dim_k,
                dtype,
                Kernel.dtype_to_str(offsets_dtype),
                use_gate=gate_mode == "head",
                l2norm=call.l2norm,
                beta_sigmoid=call.beta_sigmoid,
                allow_neg_eigval=call.allow_neg_eigval,
            )
        )
    prepare, scan = build_programs(
        call,
        num_sequences,
        gate_mode=gate_mode,
        initial_state=initial_state,
        dense=not call.varlen,
        split_output=split_output,
        strides=strides,
    )
    return gate, solve, prepare, scan


def build_programs(
    call, num_sequences, *, gate_mode, initial_state, dense, split_output, strides=None
):
    """The chunk preparation and the scan of one chunked prefill launch; *strides* is
    ``launch_programs``'s."""
    total = call.batch * call.seq_len
    plan = launch_plan(
        call.dim_k,
        call.dtype.itemsize,
        num_sequences,
        call.smem_budget,
        call.arch,
        staged_bytes=staged_bytes(call) if gate_mode == "channel" else 0,
        walk=gate_mode == "channel" or split_output,
    )
    if plan is None:
        raise ValueError(f"{num_sequences} sequences need more shared memory than the device has")
    lean, value_tile = plan
    value_tile = scan_value_tile(
        value_tile,
        call.arch,
        total=total,
        num_seqs=num_sequences,
        value_heads=call.value_heads,
        dim=call.dim_k,
    )
    dtype = Kernel.dtype_to_str(call.dtype)
    prepare_factory = chunk_programs.chunk_prepare_program
    split_options = {}
    if gate_mode == "channel" and split_prepare_enabled(call):
        prepare_factory = prepare_split.split_prepare_program
        if dense:
            # Equal-length sequences have a known chunk count; packed ones bound it.
            split_options["grid_chunks"] = call.batch * -(-call.seq_len // CHUNK_SIZE)
        if strides is not None:
            split_options["strides"] = strides
        if fast_prepare(call):
            split_options["fast"] = True
    prepare = prepare_factory(
        call.heads,
        call.value_heads,
        call.dim_k,
        call.dim_v,
        CHUNK_SIZE,
        dtype,
        call.scale,
        call.l2norm,
        total,
        num_sequences,
        lean=lean,
        gate_mode=gate_mode,
        beta_sigmoid=call.beta_sigmoid,
        allow_neg_eigval=call.allow_neg_eigval,
        **(
            {
                "gate_in_kernel": call.gate_in_kernel,
                "has_dt_bias": call.has_dt_bias,
                "lower_bound": call.lower_bound,
                "referenced": referenced_form(call),
            }
            if gate_mode == "channel"
            else {}
        ),
        **split_options,
    )
    prepare = CompiledProgram(prepare)
    if gate_mode == "channel" or split_output:
        return prepare, _split_scan(call, num_sequences, total, dtype, initial_state)
    if (
        call.arch == 89
        and gate_mode == "head"
        and dense
        and call.dim_k == 128
        and value_tile == 32
        and not call.state_v_first
    ):
        # The 32-column walk benefits from staging complete chunks separately from its tail.
        scan = chunk_programs.chunk_state_program(
            call.value_heads,
            call.dim_k,
            call.dim_v,
            CHUNK_SIZE,
            dtype,
            total,
            num_sequences,
            value_tile,
            arch=call.arch,
            with_output=True,
            initial_state=initial_state,
        )
        return prepare, CompiledProgram(scan)
    scan = chunk_programs.chunk_scan_program(
        call.value_heads,
        call.dim_k,
        call.dim_v,
        CHUNK_SIZE,
        dtype,
        total,
        num_sequences,
        value_tile=value_tile,
        state_v_first=call.state_v_first,
    )
    return prepare, CompiledProgram(scan)


def _split_scan(call, num_sequences, total, dtype, initial_state):
    """The scan as the state walk over the chunks, forming the outputs in the walk or after it.

    The returned scan takes the prepared tensors, the initial states (a state pool under
    ``call.pooled``), the offsets and the pool's slots, and returns ``(o, final_state)``; a
    pool is updated in place and returned.

    The state walk takes the narrowest value tile whose CTAs fit one wave: a narrower tile
    shortens each CTA's chain of matmuls, a second wave doubles it. Forming the outputs in
    the walk saves a launch and a round trip through global memory but lengthens the walk's
    serial chain, so the walk takes them only when its CTAs cover enough of the SMs.
    """
    value_tile = next(
        (
            width
            for width in (16, 32, 64)
            if width <= call.dim_v
            and num_sequences * call.value_heads * (call.dim_v // width) <= call.sm_count
        ),
        call.dim_v,
    )
    ctas = num_sequences * call.value_heads * (call.dim_v // value_tile)
    chunks = total // (num_sequences * CHUNK_SIZE)
    if call.arch != 90:
        # The crossovers below are set for the SM90 walk only; other architectures keep
        # the chunk-parallel output launch.
        with_output = False
    elif chunks <= 16:
        with_output = True
    elif chunks <= 256:
        with_output = ctas * 4 > call.sm_count
    else:
        with_output = ctas * 2 >= call.sm_count
    threads = 128
    if value_tile == 128 and (with_output or (call.gate_in_kernel and split_prepare_enabled(call))):
        # No narrower tile fits one wave: walk the whole state with two warpgroups.
        threads = 256
    elif with_output and value_tile == 64:
        # Two warpgroups also share the output's products.
        threads = 256
    # Past one wave, a walk launched late finishes late: packed sequences launch their walks
    # sequence by sequence, longest first, in an order sorted on the device, so the longest
    # walks start in the first wave. Within one wave every walk starts at once, and one
    # sequence leaves no order to choose; both keep the interleaved order, as do equal lengths
    # when the caller passes the offsets on the host (`launch` below). Like the crossovers
    # above, the order is set for the SM90 walk.
    sequence_major = call.arch == 90 and call.varlen and num_sequences > 1 and ctas > call.sm_count
    walk_options = (
        call.value_heads,
        call.dim_k,
        call.dim_v,
        CHUNK_SIZE,
        dtype,
        total,
        num_sequences,
        value_tile,
        threads,
    )
    walk_flags = {
        "arch": call.arch,
        "with_output": with_output,
        "initial_state": initial_state,
        "state_v_first": call.state_v_first,
        "pooled": call.pooled,
    }

    def launch(offsets, host_offsets):
        """The walk program for this call's lengths and the offsets it reads.

        Lengths the host holds and finds equal keep the interleaved walk; otherwise the
        sequence-major walk reads, after the offsets, the sequences by decreasing length.
        """
        if not sequence_major:
            return state_scan, offsets
        if host_offsets is not None:
            lengths = host_offsets.diff()
            if bool((lengths == lengths[0]).all()):
                return interleaved(), offsets
        order = torch.argsort(offsets.diff(), descending=True, stable=True)
        return state_scan, torch.cat([offsets, order.to(offsets.dtype)])

    # Built on the first packed call of equal lengths, for the call's device.
    interleaved_walk = []

    def interleaved():
        """The walk in the interleaved order, for packed calls of equal lengths."""
        if not interleaved_walk:
            with building_on(call.device):
                walk_program = chunk_programs.chunk_state_program(*walk_options, **walk_flags)
            interleaved_walk.append(CompiledProgram(walk_program))
        return interleaved_walk[0]

    state_scan = chunk_programs.chunk_state_program(
        *walk_options, **walk_flags, sequence_major=sequence_major
    )
    state_scan = CompiledProgram(state_scan)
    # A pooled walk takes the slots after the offsets and returns no state.
    if with_output:

        def walk(w, u, qg, kg, aqk, dec, h0, offsets, slots=None, *, host_offsets=None):
            program, table = launch(offsets, host_offsets)
            if call.pooled:
                return program(w, u, qg, kg, aqk, dec, h0, table, slots), h0
            return program(w, u, qg, kg, aqk, dec, h0, table)

        return walk
    output = CompiledProgram(
        chunk_programs.chunk_output_program(
            call.value_heads, call.dim_k, call.dim_v, CHUNK_SIZE, dtype, total, num_sequences
        )
    )

    def scan(w, u, qg, kg, aqk, dec, h0, offsets, slots=None, *, host_offsets=None):
        program, table = launch(offsets, host_offsets)
        if call.pooled:
            starts, values = program(w, u, kg, dec, h0, table, slots)
            final_state = h0
        else:
            starts, values, final_state = program(w, u, kg, dec, h0, table)
        return output(qg, aqk, starts, values, offsets), final_state

    return scan


def run_chunk_prefill(
    kernel, call, inputs, *, gate_mode, split_output=False, slots=None, host_offsets=None
):
    """Run one chunked prefill launch on the programs *kernel* holds for its facts.

    Under ``call.pooled`` the state in *inputs* is a pool and *slots* names each sequence's
    slot; the pool is advanced in place and returned as the final state. *host_offsets*, the
    packed offsets on the CPU when the caller has them, let the state walk read the lengths
    without the device.

    A channel gate's split SM90 preparation reads ``q``, ``k``, ``v``, ``g`` and ``beta`` in
    place when each token's row is packed and their tokens lie a whole number of 16-byte
    vectors apart and at least a row; its other preparations read packed copies. The head-gate
    and ungated preparations take packed tensors.
    """
    q, k, v, g, beta, state, offsets, a_log, dt_bias = inputs
    total = call.batch * call.seq_len
    offsets = packed_offsets(call.batch, call.seq_len, offsets, q.device)
    num_sequences = offsets.numel() - 1
    q, k, v, beta = (tensor.reshape(1, total, *tensor.shape[2:]) for tensor in (q, k, v, beta))
    if g is not None:
        g = g.reshape(1, total, *g.shape[2:])
    facts = ()
    if gate_mode == "channel" and split_prepare_enabled(call):
        q, k, v, g, beta = (token_rows(tensor) for tensor in (q, k, v, g, beta))
        strides = tuple(token_stride(tensor) for tensor in (q, k, v, g, beta))
        if any(stride is not None for stride in strides):
            facts = (strides,)
    elif gate_mode == "channel":
        q, k, v, g, beta = (tensor.contiguous() for tensor in (q, k, v, g, beta))
    # The channel-gate walk starts from zero itself when there is no initial state, so the
    # state buffer it is handed need not be filled.
    initial_state = state is not None or gate_mode != "channel"
    programs = kernel.program(
        launch_programs,
        call,
        gate_mode,
        num_sequences,
        initial_state,
        offsets.dtype,
        split_output,
        *facts,
    )
    gate_program, solve, prepare, scan = programs
    if gate_mode == "channel":
        gate = g
    elif gate_mode == "none":
        gate = torch.empty((1, total, call.value_heads), dtype=torch.float32, device=q.device)
    elif call.gate_in_kernel:
        gate = gate_program(g, offsets, a_log, dt_bias)
    else:
        gate = gate_program(g, offsets)
    if state is None:
        state = (torch.zeros if initial_state else torch.empty)(
            num_sequences,
            call.value_heads,
            call.dim_k,
            call.dim_v,
            dtype=torch.float32,
            device=q.device,
        )
    if gate_mode == "channel":
        gate_params = raw_gate_arguments(call.gate_in_kernel, a_log, dt_bias)
        prepared = prepare(q, k, v, gate, beta, offsets, *gate_params)
    else:
        inverse, _ = prefill_blocksolve_A_bthd(solve, k, gate, beta, offsets, l2norm=call.l2norm)
        prepared = prepare(q, k, v, gate, beta, offsets, inverse)
    # Only the state walk reads a pool; the other scans take no slots.
    walk = {"host_offsets": host_offsets} if gate_mode == "channel" or split_output else {}
    output, final_state = (
        scan(*prepared, state, offsets, slots, **walk)
        if call.pooled
        else scan(*prepared, state, offsets, **walk)
    )
    return output.reshape(call.batch, call.seq_len, call.value_heads, call.dim_v), final_state
