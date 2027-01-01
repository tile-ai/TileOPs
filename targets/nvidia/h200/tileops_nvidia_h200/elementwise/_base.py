"""Elementwise kernel base classes."""

import dataclasses
import functools
import math

import tilelang.language as T
import torch

from tileops._kernels.constants import VECTOR_ACCESS_BYTES
from tileops._kernels.kernel_base import Entry, Kernel, dynamic_extent_supply
from tileops.contracts.elementwise import (
    AlphaScaledBinaryFwdInterface,
    AlphaScaledCall,
    BroadcastCall,
    ElementwiseCall,
    FusedGatedCall,
    FusedGatedFwdInterface,
)
from tileops_nvidia_h200.elementwise._broadcast import (
    BroadcastPlan,
    broadcast_target,
    coalesce_broadcast_operands,
    expand_flat,
    flat,
    register_broadcast_plan,
    row_broadcast_split,
)
from tileops_nvidia_h200.elementwise._builders import (
    lane_mask_of,
    make_binary_direct,
    make_binary_direct_flat,
    make_binary_explicit,
    make_binary_register_copy,
    make_fused_gated_explicit,
    make_strided_multi_input,
    make_unary_direct,
    make_unary_regcopy,
)
from tileops_nvidia_h200.elementwise._dtype import (
    BINARY_FULL_DTYPES,
    BITWISE_DTYPES,
    FLOAT_DTYPES,
    dtype_refusal,
)
from tileops_nvidia_h200.elementwise._op_body import (
    GuardedOpFunc,
    LaneMaskedOpFunc,
    is_simple_unary,
    register_op_func,
    store_bool_as_int8,
)
from tileops_nvidia_h200.elementwise._policy import (
    TARGET_BLOCKS,
    choose_strategy,
    default_launch_config,
    elementwise_autotune_configs,
    elementwise_output_plan,
)
from tileops_nvidia_h200.tiling import align_up, row_index

__all__ = [
    "BinaryKernel",
    "FloatPredicateKernel",
    "FloatUnaryKernel",
    "FusedGatedKernel",
    "LogicalUnaryKernel",
    "MultiInputElementwiseKernel",
    "ScalarParamUnaryKernel",
    "TorchFallbackKernel",
    "UnaryKernel",
]


class _ElementwiseKernel(Kernel):
    """What every elementwise family shares: which dtypes it takes, and what it returns."""

    supported_archs: list[int] = [80, 86, 89, 90]
    # Bytes each thread carries, which sets the default ``num_per_thread``. 16
    # is one vector load. A body the memory pipe waits on sets 32, keeping a
    # second load in flight while the first element's arithmetic runs.
    BYTES_PER_THREAD: int = 16
    # The floor of the grid-filling shrink. Four keeps a staged copy wide; a body
    # costing more than its own access lowers it, for the blocks that buys.
    MIN_NUM_PER_THREAD: int = 4
    # Input dtypes admitted; ``None`` admits every dtype the builder handles.
    SUPPORTED_DTYPES = None
    # Elements a ``register_copy`` thread carries at least, up to two 16-byte vectors,
    # before the grid-filling shrink; the dtype's one vector decides above it.
    REGISTER_COPY_NUM_PER_THREAD: int = 4
    # Whether bool results are stored through an int8 buffer.
    _bool_via_int8: bool = False
    # Extent of the row a broadcast block walks, or ``None`` where blocks are not
    # cut from rows.
    row_broadcast_inner: int | None = None

    @classmethod
    def refusal(cls, call) -> str | None:
        """Refuse an element type this family's programs do not serve."""
        if cls.SUPPORTED_DTYPES is None:
            return super().refusal(call)
        return dtype_refusal(cls.SUPPORTED_DTYPES, call.dtype) or super().refusal(call)

    def _restore_output_dtype(self, result):
        return result.view(torch.bool) if self._bool_via_int8 else result

    def _resident_threads(self) -> int:
        """Threads the kernel's device holds at once."""
        target = self.build_target
        return target.sm_count * target.threads_per_sm

    def _bytes_per_thread(self, n: int) -> int:
        """The bytes each thread carries over *n* elements: ``BYTES_PER_THREAD``."""
        return self.BYTES_PER_THREAD

    def _one_wave_in_l2(self, n: int) -> bool:
        """Whether *n* elements run as one wave held in L2 (``default_launch_config``)."""
        return False

    def _launch_config(self, n: int) -> dict:
        """The default launch config over *n* elements."""
        return default_launch_config(
            strategy=self.strategy,
            input_dtype=self.dtype,
            output_dtype=self.output_dtype,
            n_total=n,
            stores_bool=not self._bool_via_int8,
            bytes_per_thread=self._bytes_per_thread(n),
            min_num_per_thread=self.MIN_NUM_PER_THREAD,
            row_broadcast_inner=self.row_broadcast_inner,
            register_copy_num_per_thread=self.REGISTER_COPY_NUM_PER_THREAD,
            resident_threads=self._resident_threads(),
            one_wave_in_l2=self._one_wave_in_l2(n),
        )

    @property
    def default_config(self) -> dict:
        return self._launch_config(self.N_total)

    @property
    def autotune_configs(self) -> list[dict]:
        return elementwise_autotune_configs(
            self.dtype,
            self.strategy,
            self.BYTES_PER_THREAD,
            self.MIN_NUM_PER_THREAD,
            self.REGISTER_COPY_NUM_PER_THREAD,
        )


class _StrategyKernel(_ElementwiseKernel):
    """An elementwise family whose kernel body is picked by a named strategy.

    A subclass overrides ``op_func`` with a static method implementing the pointwise
    operation.
    """

    autotune_accepts_random_int_inputs: bool = True
    # The result's dtype where it differs from the operands', such as ``torch.bool``.
    OUTPUT_DTYPE = None
    # Headers under ``tileops/csrc`` whose functions ``op_func`` calls.
    CSRC_HEADERS: tuple[str, ...] = ()
    # A cheaper form of ``op_func``, or ``None``: see ``GuardedOpFunc``.
    fast_func = None
    # A bool body's form over two 16-bit lanes, by dtype (``lane_compare``): see
    # ``LaneMaskedOpFunc``.
    lane_mask_func = None

    @staticmethod
    def op_func(*operands):
        raise NotImplementedError

    def _int8_body(self):
        """``op_func`` with its bool result stored as int8, with its two-lane form if any."""
        body = store_bool_as_int8(self.op_func)
        lanes = self.lane_mask_func(self.dtype_str) if self.lane_mask_func else None
        return body if lanes is None else LaneMaskedOpFunc(body, lanes)

    def init_config(self, config=None) -> None:
        Kernel.init_config(self, config)
        self.config = self._tuned_config(self.config)

    def _tuned_config(self, tuned: dict) -> dict:
        # Tuning sweeps some axes; the rest keeps its default.
        return {**self.default_config, **tuned, "strategy": self.strategy}

    def _get_effective_op_func(self):
        """The op body this kernel builds with, and the name that identifies it."""
        name = self._op_func_name()
        if self._bool_via_int8:
            return name, self._int8_body()
        if self.fast_func is not None:
            return name, GuardedOpFunc(self.op_func, self.fast_func)
        return name, self.op_func

    def _op_func_name(self) -> str:
        """Name every input that changes the op body: see ``register_op_func``.

        Module included: two classes sharing a qualname would otherwise overwrite each
        other's body.
        """
        cls = type(self)
        out = self.output_plan.kernel_output_dtype
        return f"{cls.__module__}.{cls.__qualname__}|{self.dtype_str}|{out}|{self.strategy}"


def _identity(call, *dropped: str) -> tuple:
    """*call*'s type and the facts it states but those named *dropped*: the identity of a
    kernel that takes them at launch."""
    kept = (f.name for f in dataclasses.fields(call) if f.compare and f.name not in dropped)
    return (type(call), *(getattr(call, name) for name in kept))


class _FlatKernel(_StrategyKernel):
    """A strategy kernel whose flat programs take the element count at launch.

    The untuned config names the strategy alone, and a launch of ``n`` elements runs
    ``_launch_config(n)``; a tuned config serves only the counts whose default launch equals
    that of ``_tune_count``, the count tuning timed. A program
    is keyed by what it takes from the count (``m_facts``). ``self.kernel`` builds a program
    from the launch config and, where ``counted``, the offset type ``index`` and ``whole``.
    """

    # Whether the programs take the count at launch; a program of fixed shapes does not.
    counted = True

    @property
    def default_config(self) -> dict:
        return {"strategy": self.strategy}

    def _block(self, launch: dict) -> int:
        """The elements a block of the launch config *launch* takes."""
        return launch["threads"] * (1 if self.strategy == "direct" else launch["num_per_thread"])

    def m_facts(self, cfg: dict, n: int) -> tuple:
        """``(index, threads, num_per_thread, whole)`` for *n* elements under *cfg*: the offset
        type, the launch config, and whether its blocks cover the count exactly.

        A tuned *cfg* holds for the counts the default policy launches as it launches the count
        tuning timed, unless it leaves a partial block of a count taken at launch where the
        default does not; the others keep the default.
        """
        launch = self._launch_config(n)
        if launch == self._launch_config(self._tune_count):
            tuned = {**launch, **cfg}
            # Tuning timed whole blocks; a count the default covers in whole blocks keeps them.
            if not self.counted or n % self._block(tuned) == 0 or n % self._block(launch) != 0:
                launch = tuned
        npt = 1 if self.strategy == "direct" else launch["num_per_thread"]
        return row_index(n), launch["threads"], npt, n % self._block(launch) == 0

    def _compile(self, cfg: dict, index: str, threads: int, num_per_thread: int, whole: bool):
        """The program with *index* offsets under the launch config, its blocks covering the
        count exactly where *whole*."""
        return self.kernel(**self._program_args(index, threads, num_per_thread, whole))

    def _program_args(self, index: str, threads: int, num_per_thread: int, whole: bool) -> dict:
        """The arguments ``self.kernel`` builds the program of these facts from."""
        args = {"threads": threads}
        if self.strategy != "direct":
            args["num_per_thread"] = num_per_thread
        if self.counted:
            args.update(index=index, whole=whole)
        return args

    # The config whose facts are memoized, and the facts of each count.
    _facts: tuple[dict, dict] | None = None

    def _launch(self, n: int, *flats: torch.Tensor):
        """Run the program for *n* elements on *flats*."""
        cfg = self.config
        memo = self._facts
        # Every distinct count adds an entry; a full memo starts over.
        if memo is None or memo[0] is not cfg or len(memo[1]) >= 1024:
            memo = self._facts = (cfg, {})
        facts = memo[1].get(n)
        if facts is None:
            facts = memo[1][n] = self.m_facts(cfg, n)
        return self.program(self._compile, *facts)(*flats)

    @property
    def _tune_count(self) -> int:
        """The count tuning times: a 16-byte vector a resident thread, in whole blocks of every
        candidate."""
        blocks = (self._block(c) for c in self.autotune_configs)
        vectors = self._resident_threads() * VECTOR_ACCESS_BYTES // self.dtype.itemsize
        return align_up(vectors, math.lcm(*blocks))

    @property
    def autotune_supply_prog(self):
        return dynamic_extent_supply(self._tune_count)

    @property
    def _tune_target(self):
        n = self._tune_count
        seed = self._launch_config(n)
        candidates = self.tuning_candidates(self.autotune_configs, seed)
        index, threads, npt, _ = self.m_facts(seed, n)
        # Every candidate's blocks must cover the count for the program to leave them unguarded.
        whole = all(n % self._block(c) == 0 for c in candidates)
        return self.kernel, {**seed, **self._program_args(index, threads, npt, whole)}


class UnaryKernel(_FlatKernel):
    """Template base class for unary elementwise kernels over flat elements, whose count a
    launch takes."""

    # Whether the fragment-copy program holds nvcc to 32 registers a thread, so an SM keeps
    # every thread its register file allows resident; set for a body nvcc otherwise compiles
    # past that budget.
    FULL_OCCUPANCY: bool = False

    @staticmethod
    def identity(call: ElementwiseCall) -> tuple:
        """The identity of a kernel for *call*: every fact it states but its count."""
        return _identity(call, "n_total")

    @classmethod
    def entry_for(cls, call: ElementwiseCall) -> Entry:
        return cls.identity(call), lambda: cls(call.dtype)

    def __init__(self, dtype):
        super().__init__()
        self.dtype = dtype
        self.strategy = choose_strategy(dtype, self.OUTPUT_DTYPE)
        self.output_plan = elementwise_output_plan(dtype, self.OUTPUT_DTYPE, strategy=self.strategy)
        self.output_dtype = self.output_plan.logical_dtype
        self._bool_via_int8 = self.output_plan.bool_via_int8
        self._body = self._get_effective_op_func()
        self.kernel = self._build_kernel()
        self.init_config()

    @functools.cached_property
    def _simple_in_l2(self) -> bool:
        """Whether the body is simple and its result as wide as its input, so a wave held in
        L2 pays."""
        if self.dtype.itemsize != self.output_dtype.itemsize:
            return False
        return is_simple_unary(self._body[1], self.dtype_str)

    def _one_wave_in_l2(self, n: int) -> bool:
        return self._simple_in_l2 and self.fits_l2_budget(
            n, 2 * self.dtype.itemsize, self.build_target.l2_bytes
        )

    @staticmethod
    def fits_l2_budget(n_total: int, bytes_per_element: int, l2_bytes: int) -> bool:
        """Whether *n_total* elements of *bytes_per_element* fit three quarters of L2; the
        other quarter is left to other cache traffic."""
        return 4 * n_total * bytes_per_element <= 3 * l2_bytes

    def _launch_config(self, n: int) -> dict:
        cfg = super()._launch_config(n)
        # Block dispatch, not DRAM, paces a long grid of two-lane-form runs
        # (``LaneMaskedOpFunc``); CUDA's largest block cuts the dispatches eightfold.
        widest_threads = 1024
        npt = cfg.get("num_per_thread", 0)
        wide_block = widest_threads * npt
        if (
            lane_mask_of(self._body[1], npt) is not None
            and n % wide_block == 0
            and n >= wide_block * TARGET_BLOCKS
        ):
            cfg["threads"] = widest_threads
        return cfg

    def _build_kernel(self):
        effective_op = register_op_func(*self._body)
        out = self.output_plan.kernel_output_dtype
        if self.strategy == "direct":
            return make_unary_direct(self.dtype_str, effective_op, out)
        return make_unary_regcopy(
            self.dtype_str, effective_op, out, self.CSRC_HEADERS, self.FULL_OCCUPANCY
        )

    def forward(self, x):
        self._require_devices(x=x)
        result = self._launch(x.numel(), flat(x))
        return self._restore_output_dtype(result).reshape(x.shape)


class BinaryKernel(_FlatKernel):
    """Template base class for binary elementwise kernels with N-dim broadcast.

    A kernel built without operand shapes serves operands of one shape, whose count a launch
    takes; one built for two shapes serves those.
    """

    # Sixteen elements a thread, capped at two 16-byte vectors, keep two loads of a 2-,
    # 4- or 8-byte operand in flight; a single load streams slower, except for an 8-byte
    # operand on a long launch (see ``default_launch_config``). A 1-byte operand's
    # sixteen are one vector. A body whose arithmetic outlasts that second 2-byte load
    # sets 8; one whose arithmetic outlasts any load sets 4.
    REGISTER_COPY_NUM_PER_THREAD = 16

    @staticmethod
    def operand_shapes(call: BroadcastCall) -> tuple:
        """The operand shapes a kernel for *call* is built for: none where they are one shape
        but for leading ones, so that neither broadcasts."""
        a, b = call.a_shape, call.b_shape
        longer, shorter = (a, b) if len(a) >= len(b) else (b, a)
        lead = len(longer) - len(shorter)
        if longer[lead:] == shorter and all(d == 1 for d in longer[:lead]):
            return None, None
        return a, b

    @classmethod
    def identity(cls, call: BroadcastCall) -> tuple:
        """The identity of a kernel for *call*: every fact it states, its operand shapes only
        where they differ."""
        return _identity(call, "a_shape", "b_shape"), cls.operand_shapes(call)

    @classmethod
    def entry_for(cls, call: BroadcastCall) -> Entry:
        return cls.identity(call), lambda: cls(*cls.operand_shapes(call), call.dtype)

    def __init__(self, a_shape, b_shape, dtype):
        """Build for operands of *a_shape* and *b_shape*, or of one shape where both are
        ``None``."""
        super().__init__()
        self.a_shape = a_shape
        self.dtype = dtype
        same_shape = a_shape is None
        if not same_shape:
            out_shape, coalesced_shape, strides = coalesce_broadcast_operands(a_shape, b_shape)
            self.result_shape = tuple(torch.broadcast_shapes(a_shape, b_shape))
            self.N_total = math.prod(out_shape)
            self.a_numel = math.prod(a_shape)
            self.b_numel = math.prod(b_shape)
            self.coalesced_shape = coalesced_shape
            self.a_strides, self.b_strides = strides
            split = row_broadcast_split(coalesced_shape, *strides)
            self.row_broadcast_inner = None if split is None else split[1]
        self.counted = same_shape
        self.strategy = choose_strategy(dtype, self.OUTPUT_DTYPE, same_shape=same_shape)
        self.output_plan = elementwise_output_plan(dtype, self.OUTPUT_DTYPE, strategy=self.strategy)
        self.output_dtype = self.output_plan.logical_dtype
        self._bool_via_int8 = self.output_plan.bool_via_int8
        self.kernel = self._build_kernel()
        self.init_config()

    @property
    def stage_broadcast(self) -> bool:
        """Whether a broadcast block reads and writes through fragments.

        A predicate body cannot vectorise (``boolx<N>`` has no CUDA type) and drags the
        loads and stores sharing its loop to its own width; staging keeps them wide. A body
        that scalarises for another reason overrides this.
        """
        return self.output_dtype == torch.bool

    @property
    def bias_rows(self) -> int | None:
        """Rows sharing a thread's bias vector, or ``None`` for a register-heavy body."""
        return 4

    @property
    def _tune_count(self) -> int:
        return super()._tune_count if self.counted else self.N_total

    def _build_kernel(self):
        effective_op = register_op_func(*self._get_effective_op_func())
        out = self.output_plan.kernel_output_dtype
        if self.counted:
            make = (
                make_binary_direct_flat if self.strategy == "direct" else make_binary_register_copy
            )
            return make(self.dtype_str, effective_op, out, self.CSRC_HEADERS)
        plan = register_broadcast_plan(
            BroadcastPlan(self.coalesced_shape, self.a_strides, self.b_strides)
        )
        args = (self.N_total, self.dtype_str, effective_op, plan, self.a_numel, self.b_numel, out)
        if self.strategy == "direct":
            return make_binary_direct(*args, self.CSRC_HEADERS)
        return make_binary_explicit(
            *args,
            self.CSRC_HEADERS,
            self.stage_broadcast,
            self.bias_rows,
            self._resident_threads(),
        )

    def forward(self, a, b):
        self._require_devices(a=a, b=b)
        n = a.numel() if self.counted else self.N_total
        result = self._launch(n, flat(a), flat(b))
        if self.a_shape is not None:
            shape = self.result_shape
        else:
            # Neither operand broadcasts: the result takes the shape with more leading ones.
            shape = a.shape if a.dim() >= b.dim() else b.shape
        return self._restore_output_dtype(result).reshape(shape)


class FusedGatedKernel(_StrategyKernel, FusedGatedFwdInterface):
    """Template base class for ``y = activation(x[:, :N]) * x[:, N:]`` over an ``(M, 2N)`` x.

    A subclass overrides ``activation_func`` with a static method.
    """

    row_scaled = False

    @staticmethod
    def activation_func(x):
        """Activation function. Must be overridden by subclass."""
        raise NotImplementedError

    @classmethod
    def entry_for(cls, call: FusedGatedCall) -> Entry:
        return call, lambda: cls(call.m, call.n, call.dtype)

    def __init__(self, M, N, dtype):
        super().__init__()
        self.M = M
        self.N = N
        self.N_total = M * N
        self.dtype = dtype
        self.strategy = "explicit_parallel"
        self.output_dtype = dtype
        self.kernel = make_fused_gated_explicit(
            M, N, self.dtype_str, register_op_func(*self._get_effective_op_func()), self.row_scaled
        )
        self.init_config()

    def init_config(self, config=None) -> None:
        super().init_config(config)
        self.program(self._compile)

    def _compile(self, cfg: dict):
        """The program ``forward`` launches, compiled from *cfg*."""
        return self.kernel(cfg["threads"], cfg["num_per_thread"])

    def _get_effective_op_func(self):
        """The op body this kernel builds with, and the name that identifies it."""
        act = self.activation_func

        def fused_op(gate, value):
            return act(gate) * value

        cls = type(self)
        name = f"{cls.__module__}.{cls.__qualname__}|{self.dtype_str}|{self.strategy}"
        return name, fused_op

    @property
    def default_config(self) -> dict:
        cfg = super().default_config
        # A grid under TARGET_BLOCKS waits on latency per block launched, so it doubles its
        # threads per block where that cuts the blocks a row takes. Below 16 blocks each
        # block's share of the row sets the latency instead.
        min_blocks = 16
        width = cfg["threads"] * cfg["num_per_thread"]
        row_blocks = math.ceil(self.N / width)
        blocks = self.M * row_blocks
        if min_blocks <= blocks < TARGET_BLOCKS and math.ceil(self.N / (2 * width)) < row_blocks:
            cfg["threads"] *= 2
        return cfg

    def forward(self, x):
        self._require_devices(x=x)
        result = self.program(self._compile)(x)
        return self._restore_output_dtype(result)


class FloatUnaryKernel(UnaryKernel):
    """Unary kernel base for float-only elementwise ops."""

    SUPPORTED_DTYPES = FLOAT_DTYPES


class FloatPredicateKernel(FloatUnaryKernel):
    """Unary kernel base for float predicates with bool output."""

    OUTPUT_DTYPE = torch.bool


class LogicalUnaryKernel(UnaryKernel):
    """Unary kernel base for logical predicates with bool output."""

    SUPPORTED_DTYPES = BINARY_FULL_DTYPES
    OUTPUT_DTYPE = torch.bool


def _bool_operand_refusal(call) -> str | None:
    """The refusal of a uint8-storage kernel, which serves bool operands only."""
    return None if call.dtype == torch.bool else f"serves bool operands, not {call.dtype}"


class Uint8StorageUnaryKernel(UnaryKernel):
    """Unary kernel that computes on uint8 but accepts and returns bool; it serves the bool
    calls of the key it is preferred over."""

    @classmethod
    def refusal(cls, call) -> str | None:
        return _bool_operand_refusal(call)

    @classmethod
    def entry_for(cls, call: ElementwiseCall) -> Entry:
        return cls.identity(call), lambda: cls(torch.uint8)

    def forward(self, x):
        as_bool = x.dtype == torch.bool
        if as_bool:
            x = x.view(torch.uint8)
        result = super().forward(x)
        return result.view(torch.bool) if as_bool else result


class Uint8StorageBinaryKernel(BinaryKernel):
    """Binary kernel that computes on uint8 but accepts and returns bool; it serves the bool
    calls of the key it is preferred over."""

    @classmethod
    def refusal(cls, call) -> str | None:
        return _bool_operand_refusal(call)

    @classmethod
    def entry_for(cls, call: BroadcastCall) -> Entry:
        return cls.identity(call), lambda: cls(*cls.operand_shapes(call), torch.uint8)

    def forward(self, a, b):
        as_bool = a.dtype == torch.bool
        if as_bool:
            a = a.view(torch.uint8)
        if b.dtype == torch.bool:
            b = b.view(torch.uint8)
        result = super().forward(a, b)
        return result.view(torch.bool) if as_bool else result


class AlphaScaledBinaryKernel(BinaryKernel, AlphaScaledBinaryFwdInterface):
    """Shared base for ``y = a (op) alpha * b`` kernels; subclasses set ``_combine``.

    ``alpha`` is baked into the body, one specialization per value.
    """

    @staticmethod
    def _combine(a, scaled_b):
        raise NotImplementedError

    @classmethod
    def entry_for(cls, call: AlphaScaledCall) -> Entry:
        return cls.identity(call), lambda: cls(
            *cls.operand_shapes(call), call.dtype, alpha=call.alpha
        )

    def __init__(self, a_shape, b_shape, dtype, *, alpha=1):
        self._alpha = alpha
        super().__init__(a_shape, b_shape, dtype)

    def _alpha_op_func(self):
        """The binary body with ``alpha`` baked in.

        A float input scales in fp32; an integer or bool input scales natively, with alpha
        coerced through the input dtype as PyTorch does (uint8 alpha=-1 -> 255; bool
        alpha=2 -> True).
        """
        alpha = self._alpha
        combine = type(self)._combine

        if alpha == 1:

            def op_func(a, b):
                return combine(a, b)

            return op_func

        if self.dtype in BITWISE_DTYPES:
            # Wrapped in Python: TVM rejects a negative literal cast to an unsigned dtype.
            if self.dtype is torch.bool:
                int_alpha = int(bool(alpha))
            else:
                info = torch.iinfo(self.dtype)
                width = info.max - info.min + 1
                int_alpha = int(alpha)
                if int_alpha < info.min or int_alpha > info.max:
                    int_alpha = ((int_alpha - info.min) % width) + info.min

            def op_func(a, b):
                scaled_b = T.cast(int_alpha, a.dtype) * b
                return combine(a, scaled_b)

            return op_func

        def op_func(a, b):
            scaled_b = T.cast(T.cast(alpha, "float32") * T.cast(b, "float32"), a.dtype)
            return combine(a, scaled_b)

        return op_func

    def _get_effective_op_func(self):
        return f"{self._op_func_name()}|alpha={self._alpha!r}", self._alpha_op_func()


class ScalarParamUnaryKernel(UnaryKernel):
    """A unary kernel whose op body bakes in construction-time scalars.

    Every distinct value is its own specialization. The keyword arguments are the
    scalars; a subclass implements ``_make_op_func`` taking them.
    """

    SUPPORTED_DTYPES = FLOAT_DTYPES

    def __init__(self, dtype, **params):
        self.params = params
        super().__init__(dtype)

    def _make_op_func(self, **params):
        """Return the op body for this specialization's scalars."""
        raise NotImplementedError

    def _get_effective_op_func(self):
        key = "|".join(f"{name}={value!r}" for name, value in self.params.items())
        return f"{self._op_func_name()}|{key}", self._make_op_func(**self.params)


class MultiInputElementwiseKernel(_ElementwiseKernel):
    """Several inputs broadcast to one shape, one output.

    Subclasses define ``_builder`` (the ``@target_cache`` builder of the flat program),
    ``_builder_args`` (its positional arguments after ``N_total`` and the dtype string)
    and ``_element`` (the per-element body of the in-place program), and describe their
    forward arguments in ``INPUTS`` as ``(name, kind)`` pairs in PrimFunc parameter order:

    =========== =============================================================
    ``tile``    flattened; holds the output's element count on the flat
                program, its own on the in-place one
    ``mask``    the same, reinterpreted as uint8 -- this backend has no
                vectorised bool
    ``value``   a 0-dim scalar reshaped to a length-one buffer
    =========== =============================================================

    An argument the call leaves as ``None`` names no PrimFunc parameter.
    """

    SUPPORTED_DTYPES = FLOAT_DTYPES
    INPUTS: tuple = ()
    # The only integer inputs are uint8 cond/mask tensors, which select results.
    autotune_accepts_random_int_inputs: bool = True
    _builder = None
    # The flat program stages through fragments, as `register_copy` does.
    strategy = "register_copy"

    @classmethod
    def entry_for(cls, call: ElementwiseCall) -> Entry:
        return call, lambda: cls(call.n_total, call.dtype)

    def __init__(self, N_total, dtype):
        super().__init__()
        self.N_total = N_total
        self.dtype = dtype
        self.output_dtype = dtype
        self.kernel = self._builder(self.N_total, self.dtype_str, *self._builder_args())
        self.init_config()

    def _builder_args(self) -> tuple:
        """Return the builder's positional args after ``N_total`` and the dtype."""
        return ()

    @property
    def default_config(self):
        cfg = super().default_config
        return {"threads": cfg["threads"], "num_per_thread": cfg["num_per_thread"]}

    def init_config(self, config=None):
        Kernel.init_config(self, config)
        self.program(self._compile)

    def _element(self, *values):
        """The output element from one element of each operand the call passes, in ``INPUTS``
        order: what the in-place program computes per element."""
        raise NotImplementedError

    def _run(self, **tensors):
        """Run on the named inputs and restore the call's shape.

        The first ``tile`` input carries the semantic dtype; a bool one computes in uint8
        storage. Operands that all hold the output's element count take the flat program;
        otherwise each operand is read in place at its own strides.
        """
        self._require_devices(**tensors)
        present = [(name, kind) for name, kind in self.INPUTS if tensors.get(name) is not None]
        out_shape = broadcast_target(*(tensors[n] for n, kind in present if kind != "value"))
        as_bool = tensors[next(n for n, kind in present if kind == "tile")].dtype == torch.bool
        in_place = any(
            kind != "value" and tensors[name].numel() != self.N_total for name, kind in present
        )

        args = []
        for name, kind in present:
            tensor = tensors[name]
            if kind == "value":
                tensor = tensor.contiguous().reshape(1)
                args.append(tensor.view(torch.uint8) if as_bool else tensor)
                continue
            if kind == "mask" or as_bool:
                tensor = tensor.view(torch.uint8)
            args.append(flat(tensor.contiguous()) if in_place else expand_flat(tensor, out_shape))

        if in_place:
            shapes = [() if kind == "value" else tuple(tensors[n].shape) for n, kind in present]
            _, coalesced_shape, strides = coalesce_broadcast_operands(*shapes)
            numels = tuple(arg.numel() for arg in args)
            dtypes = tuple(self.dtype_to_str(arg.dtype) for arg in args)
            program = self.program(self._compile_strided, coalesced_shape, strides, numels, dtypes)
        else:
            program = self.program(self._compile)
        result = program(*args).reshape(out_shape)
        return result.view(torch.bool) if as_bool else result

    def _compile_strided(self, cfg: dict, coalesced_shape, strides, numels, dtypes):
        """The program for one in-place layout of the operands, compiled from *cfg*."""
        return make_strided_multi_input(
            self.N_total,
            self.dtype_to_str(torch.uint8 if self.dtype == torch.bool else self.output_dtype),
            dtypes,
            coalesced_shape,
            strides,
            numels,
            self._element,
            cfg["threads"],
            cfg["num_per_thread"],
        )


class TorchFallbackKernel(Kernel):
    """Torch's answer for element types this backend compiles no program for.

    Every call shares one entry, and it exposes no program to tune.
    """

    # The element types this class answers for; a subclass states its own.
    SUPPORTED_DTYPES: tuple = ()

    @staticmethod
    def handler(input: "torch.Tensor") -> "torch.Tensor":
        """The answer for one input. Must be overridden by subclass."""
        raise NotImplementedError

    @classmethod
    def refusal(cls, call) -> str | None:
        return dtype_refusal(cls.SUPPORTED_DTYPES, call.dtype) or super().refusal(call)

    @classmethod
    def entry_for(cls, call) -> Entry:
        return (), lambda: cls()

    def forward(self, input: "torch.Tensor") -> "torch.Tensor":
        # Contiguous like the compiled path: the layout must not depend on the element type.
        return type(self).handler(input).contiguous()
