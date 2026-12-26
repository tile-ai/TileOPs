"""A kernel's published generation: one configuration and the programs compiled from it
(docs/design/ops-design-reference.md § Base Classes).

The kernel here runs on the CPU and compiles a Python function, so publication and the program
table are checked without a device.
"""

import threading
import time
from types import SimpleNamespace

import pytest
import torch

from tileops._kernels.kernel_base import Kernel

pytestmark = pytest.mark.smoke


class _Scaling(Kernel):
    """Scales its input by the configured factor, one program per row count."""

    devices = frozenset({"cpu"})
    autotune_configs = [{"scale": 3}]
    default_config = property(lambda self: {"scale": 2})

    def __init__(self) -> None:
        super().__init__()
        self.init_config()
        self.kernel, self.compiled = object(), []

    def _compile(self, cfg: dict, rows: int):
        self.compiled.append((cfg["scale"], rows))
        return lambda x, scale=cfg["scale"]: x * scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.program(self._compile, x.shape[0])(x)

    def tune_jit_kernel(self, jit_kernel, configs, **kwargs):
        return SimpleNamespace(config=dict(configs[0]))


def _together(*targets) -> None:
    """Run each of *targets* on its own thread, all released at once, and wait for them."""
    start = threading.Barrier(len(targets))
    threads = [threading.Thread(target=lambda t=t: (start.wait(), t())) for t in targets]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


def _raising(*args, **kwargs):
    raise RuntimeError("the build failed")


def test_a_launch_runs_a_program_of_the_published_generation():
    """A program is compiled once per generation and launch facts; a new generation's
    launches compile again from its configuration, which no one changes in place."""
    kernel, one = _Scaling(), torch.ones(1)
    for x in (one, one, torch.ones(2), one):
        kernel(x)
    assert kernel.compiled == [(2, 1), (2, 2)]
    kernel.config = {"scale": 5}
    assert kernel(one).tolist() == [5] and kernel.compiled[-1] == (5, 1)
    published = {"scale": 5, "nested": {"scale": 5}, "scales": [5]}
    kernel.config = published
    published["nested"]["scale"] = published["scales"][0] = 6
    assert kernel.config["nested"] == {"scale": 5} and kernel.config["scales"] == (5,)
    config = kernel.config
    for container, key in ((config, "scale"), (config["nested"], "scale"), (config["scales"], 0)):
        with pytest.raises(TypeError):
            container[key] = 7


def test_a_launch_runs_the_one_generation_pinned_for_it():
    """A launch keeps the generation it started with while another is published, a tried
    configuration runs only the trying thread's launches, and a pin leaves the tuning
    fingerprint of the kernel alone."""
    from tileops._kernels.autotune import supply_fingerprint

    kernel, one, seen = _Scaling(), torch.ones(1), []
    kernel._compile = lambda cfg, rows: lambda x: x * cfg["scale"]
    fingerprint = supply_fingerprint(kernel.forward)
    kernel(one)
    assert supply_fingerprint(kernel.forward) == fingerprint

    def compile_and_publish(cfg, rows):
        kernel.config = {"scale": 9}
        seen.append(kernel.config["scale"])
        return lambda x: x * cfg["scale"]

    kernel._compile = compile_and_publish
    assert kernel(torch.ones(2)).tolist() == [2, 2] and seen == [2]
    del kernel._compile
    elsewhere = []
    with kernel._trying({"scale": 4}):
        assert kernel(one).tolist() == [4]
        _together(lambda: elsewhere.append(kernel(one).tolist()))
    assert elsewhere == [[9]] and kernel.config == {"scale": 9}


def test_a_failed_tuning_or_build_publishes_nothing(monkeypatch):
    """A tuning, a build, a publication's compile, a build of the first launch under a tuned
    config or a row-tiled sweep's rebuild that raises leaves the published generation
    serving, and a later attempt that succeeds publishes."""
    import tileops._kernels.autotune as autotune
    from tileops._kernels.reduction._primitives import RowTiledAutotuneMixin

    kernel, one = _Scaling(), torch.ones(1)
    kernel(one)
    published = kernel._generation
    kernel.tune_jit_kernel = _raising
    for attempt in (kernel.autotune, lambda: kernel.program(_raising, 7)):
        with pytest.raises(RuntimeError, match="build failed"):
            attempt()
    with pytest.raises(RuntimeError, match="build failed"):
        kernel._publish({"scale": 6}, _raising)
    assert kernel._generation is published and kernel(one).tolist() == [2]
    assert kernel.program(lambda cfg, rows: rows * cfg["scale"], 7) == 14
    kernel._publish({"scale": 6}, lambda cfg: cfg["scale"])
    del kernel.tune_jit_kernel
    # A launch whose first program builds and whose second raises.
    previous = kernel._generation
    kernel.forward = lambda x: kernel.program(lambda cfg, n: x.mul, 0)(2) + kernel.program(_raising)
    kernel.autotune()
    with pytest.raises(RuntimeError, match="build failed"):
        kernel(one)
    assert kernel._generation is previous, "a tuned config whose launch failed to build stays"
    del kernel.forward
    kernel.autotune()
    assert kernel.config == {"scale": 3} and kernel(one).tolist() == [3]

    class Rows(RowTiledAutotuneMixin, Kernel):
        devices = frozenset({"cpu"})
        autotune_configs = [{"block_m": 1, "threads": 128, "tile_n": n} for n in (64, 32)]
        default_config = property(lambda self: {**self.autotune_configs[0], "tile_n": 64})

        def forward(self, x):
            return x

        def __init__(self) -> None:
            super().__init__()
            self._tile_n, self.built = 64, []
            self.kernel = self._build_row_kernel(64)
            self.init_config()

        def _build_row_kernel(self, tile_n: int):
            # The sweep builds each candidate once; the winner's rebuild raises.
            if tile_n in self.built and tile_n != 64:
                raise RuntimeError("the rebuild failed")
            self.built.append(tile_n)
            return object()

        def _call_autotuned_kernel(self, tuned, kernel, config):
            return tuned

    # The sweep times tile 64, then tile 32 faster, and picks tile 32.
    latencies = iter([2.0, 1.0])

    def tuner(configs, **kwargs):
        return lambda kernel: SimpleNamespace(latency=next(latencies), config=configs[0])

    monkeypatch.setattr(autotune, "autotune", tuner)
    rows = Rows()
    published = rows._generation
    with pytest.raises(RuntimeError, match="rebuild failed"):
        rows.autotune()
    assert rows._generation is published and rows._tile_n == 64


class _Slow(_Scaling):
    """Compiles slowly, and launches two programs per call."""

    def _compile(self, cfg: dict, rows: int):
        time.sleep(self.delay)
        return super()._compile(cfg, rows)

    def forward(self, x: torch.Tensor) -> tuple:
        return tuple(self.program(self._compile, n)(x) for n in (x.shape[0], -x.shape[0]))


def test_concurrent_launches_build_each_program_once_from_one_generation():
    """Launches that miss a program together compile it once, and launches entering a kernel
    while another thread publishes each run every program of one launch from one generation."""
    kernel, results = _Slow(), []
    kernel.delay = 0.01
    _together(*[lambda: results.append(kernel(torch.ones(3))[0].tolist())] * 4)
    assert (kernel.compiled, results) == ([(2, 3), (2, -3)], [[2, 2, 2]] * 4)

    for _ in range(5):
        kernel, mixed = _Slow(), []
        kernel.delay = 0.001

        def launch(kernel=kernel, mixed=mixed):
            for rows in range(1, 9):
                first, second = kernel(torch.ones(rows))
                mixed.append(first.tolist() != second.tolist())

        def publish(kernel=kernel):
            for scale in range(3, 40):
                kernel.config = {"scale": scale}
                time.sleep(0.0005)

        _together(*[launch] * 8, publish)
        assert mixed == [False] * 64


def _param(shape):
    """An FP32 tensor parameter of a TileLang program."""
    dtype = SimpleNamespace(bits=32)
    return SimpleNamespace(shape=shape, dtype=dtype, torch_dtype=lambda: torch.float32)


def _tvm_ffi_adapter(monkeypatch, *, prim_func=None, **attrs):
    """A TVM FFI adapter holding *attrs* with ``prim_func`` stubbed to *prim_func*."""
    from tilelang.jit.adapter.tvm_ffi import TVMFFIKernelAdapter

    monkeypatch.setattr(TVMFFIKernelAdapter, "prim_func", property(lambda self: vars(self)["prim"]))
    adapter = object.__new__(TVMFFIKernelAdapter)
    vars(adapter).update(prim=prim_func or SimpleNamespace(attrs=None), **attrs)
    return adapter


def _host_mapped_prim_func():
    """A stub ``PrimFunc`` whose parameter 0 is host-mapped global memory."""
    from tilelang.engine.host_mapped import HOST_MAPPED_PARAMS_ATTR

    mapped = object()
    return SimpleNamespace(
        attrs={HOST_MAPPED_PARAMS_ATTR: [0]},
        params=[mapped],
        buffer_map={mapped: SimpleNamespace(scope=lambda: "global")},
    )


def test_a_compiled_program_returns_its_outputs_in_the_order_it_names_them(monkeypatch):
    """A program naming its outputs out of parameter order returns them in its own order,
    as TileLang does."""
    from tileops._kernels.kernel_base import CompiledProgram

    adapter = _tvm_ffi_adapter(
        monkeypatch,
        result_idx=[2, 1],
        params=[_param([1])] * 3,
        executable=lambda x, first, second: (first.fill_(10.0), second.fill_(20.0)),
    )
    program = CompiledProgram(SimpleNamespace(adapter=adapter))
    assert [t.item() for t in program(torch.zeros(1))] == [20.0, 10.0]


class _Launching:
    """A TileLang program: its TVM FFI adapter, and the launches TileLang ran for it."""

    def __init__(self, adapter) -> None:
        self.adapter, self.launched = adapter, []

    def __call__(self, *inputs):
        self.launched.append(inputs)
        return "launched by TileLang"


def _allocating(monkeypatch, returned: int, prim_func=None):
    """A TVM FFI adapter whose executable takes two inputs and an allocator anchor and
    allocates *returned* outputs, and the argument tuples it was called with. Its
    `prim_func`, which TileLang reads from the compiled module, is *prim_func*."""
    calls = []

    def executable(scalar, tensor, anchor):
        calls.append((scalar, tensor, anchor))
        outputs = tuple(torch.full_like(anchor, float(i)) for i in range(returned))
        return outputs[0] if returned == 1 else outputs

    adapter = _tvm_ffi_adapter(
        monkeypatch,
        prim_func=prim_func,
        result_idx=list(range(2, 2 + returned)),
        params=[None] * (2 + returned),
        executable=executable,
        _ffi_callee_allocated_output_abi=True,
    )
    return adapter, calls


def _caller_allocated(monkeypatch, returned: int, prim_func=None):
    """A TVM FFI adapter under the caller-allocated ABI: two inputs followed by *returned*
    caller-allocated outputs (zero for an ``out_idx=[]`` in-place program)."""
    calls = []

    def executable(*args):
        calls.append(args)
        for i, out in enumerate(args[2:]):
            out.fill_(float(i))

    adapter = _tvm_ffi_adapter(
        monkeypatch,
        prim_func=prim_func,
        result_idx=list(range(2, 2 + returned)),
        params=[None, None, *[_param([2])] * returned],
        executable=executable,
    )
    return adapter, calls


def _program_for_mode(monkeypatch, mode: str, prim_func=None):
    """A ``(adapter, calls)`` pair for one of ``CompiledProgram``'s launch paths."""
    if mode == "callee-allocated":
        return _allocating(monkeypatch, 1, prim_func)
    returned = {"in-place": 0, "single-output": 1, "multi-output": 2}[mode]
    return _caller_allocated(monkeypatch, returned, prim_func)


@pytest.mark.cuda_only("cuda-kernel")
@pytest.mark.parametrize(
    "returned, result_type, firsts",
    [
        pytest.param(1, torch.Tensor, [0.0], id="one-output"),
        pytest.param(2, list, [0.0, 1.0], id="two-outputs"),
    ],
)
def test_a_program_allocating_its_outputs_is_called_with_its_first_tensor_as_anchor(
    monkeypatch, returned, result_type, firsts
):
    """An executable that allocates its outputs is called as TileLang calls it, its first
    tensor input passed once more as the allocator's anchor; one output comes back bare and
    several as a list."""
    from tileops._kernels.kernel_base import CompiledProgram

    adapter, calls = _allocating(monkeypatch, returned)
    jit = _Launching(adapter)
    x = torch.ones(2, device="cuda")
    result = CompiledProgram(jit)(3, x)
    assert jit.launched == [] and len(calls) == 1
    assert calls[0][0] == 3 and calls[0][1] is x and calls[0][2] is x
    assert type(result) is result_type
    outputs = [result] if result_type is torch.Tensor else result
    assert [t[0].item() for t in outputs] == firsts


def test_a_program_allocating_its_outputs_leaves_launches_without_dlpack_exchange_to_tilelang(
    monkeypatch,
):
    """Without Torch's DLPack allocator exchange, which TileLang requires for this ABI, every
    launch runs through TileLang, which raises its own error."""
    from tileops._kernels.kernel_base import CompiledProgram

    # Importing TVM FFI may install the exchange, so the adapter is made first.
    adapter, calls = _allocating(monkeypatch, 1)
    for name in ("__dlpack_c_exchange_api__", "__c_dlpack_exchange_api__"):
        monkeypatch.delattr(torch.Tensor, name, raising=False)
    program = CompiledProgram(_Launching(adapter))
    assert program.adapter is None
    assert program(3, torch.ones(2)) == "launched by TileLang"
    assert calls == []


def _tensor_on_device(device) -> torch.Tensor:
    """A CPU-backed tensor whose ``device`` property reports *device*, for device-guard checks."""

    class _DeviceTensor(torch.Tensor):
        @property
        def device(self):
            return device

    return _DeviceTensor._make_subclass(_DeviceTensor, torch.ones(2))


def test_a_compiled_program_leaves_other_launches_to_tilelang(monkeypatch):
    """A launch without a tensor or off CUDA runs through TileLang under the callee-allocated
    ABI, and every host-mapped or NPU launch runs through TileLang regardless of ABI."""
    from tileops._kernels import kernel_base

    adapter, calls = _allocating(monkeypatch, 1)
    program = kernel_base.CompiledProgram(_Launching(adapter))
    assert program(3, 4) == "launched by TileLang"
    assert program(3, torch.ones(2)) == "launched by TileLang"
    with pytest.raises(ValueError, match="expected 2 inputs"):
        program(torch.ones(2))
    assert calls == []

    modes = ("callee-allocated", "in-place", "single-output", "multi-output")
    prim_func = _host_mapped_prim_func()
    for mode in modes:
        adapter, mode_calls = _program_for_mode(monkeypatch, mode, prim_func)
        program = kernel_base.CompiledProgram(_Launching(adapter))
        assert program.adapter is None, mode
        assert program(3, torch.ones(2)) == "launched by TileLang", mode
        assert mode_calls == []

    npu = SimpleNamespace(type="npu", index=0)
    npu_tensor = _tensor_on_device(npu)
    for mode in modes:
        adapter, mode_calls = _program_for_mode(monkeypatch, mode)
        program = kernel_base.CompiledProgram(_Launching(adapter))
        assert program(3, npu_tensor) == "launched by TileLang", mode
        assert mode_calls == []

    monkeypatch.setattr(kernel_base, "current_device", lambda: npu)
    adapter, mode_calls = _caller_allocated(monkeypatch, 1)
    program = kernel_base.CompiledProgram(_Launching(adapter))
    assert program(3, 4) == "launched by TileLang"
    assert mode_calls == []


def test_a_compiled_program_leaves_a_launch_off_the_current_device_to_tilelang(
    monkeypatch, two_devices
):
    """A launch whose first tensor is on another CUDA device than the current one runs through
    TileLang, which switches to the tensor's device and restores the current one."""
    from tileops._kernels.kernel_base import CompiledProgram
    from workloads.device import run_device_is_cuda

    if not run_device_is_cuda():
        pytest.skip("off-device CUDA switching runs on CUDA devices only")
    for mode in ("callee-allocated", "in-place", "single-output", "multi-output"):
        adapter, calls = _program_for_mode(monkeypatch, mode)
        program = CompiledProgram(_Launching(adapter))
        with torch.accelerator.device_index(two_devices[0].index):
            assert program(3, torch.ones(2, device=two_devices[1])) == "launched by TileLang", mode
        assert calls == []


def test_a_compiled_program_checks_current_cuda_device_for_every_launch_path(monkeypatch):
    """Every ``CompiledProgram`` launch path falls back to TileLang when a CUDA input is off
    the current device, and takes the direct executable path when the device matches."""
    from tileops._kernels.kernel_base import CompiledProgram

    cuda_one = torch.device("cuda", 1)  # lint: device-literal allow: synthetic device without GPU
    cuda_tensor = _tensor_on_device(cuda_one)
    monkeypatch.setattr(torch._C, "_cuda_getDevice", lambda: 0, raising=False)
    for mode in ("callee-allocated", "in-place", "single-output", "multi-output"):
        adapter, calls = _program_for_mode(monkeypatch, mode)
        program = CompiledProgram(_Launching(adapter))
        assert program.adapter is adapter, mode
        assert program(3, cuda_tensor) == "launched by TileLang", mode
        assert calls == []

    # Same-device match takes the direct path without allocating device memory for in-place
    # and callee-allocated launches.
    monkeypatch.setattr(torch._C, "_cuda_getDevice", lambda: 1, raising=False)
    for mode in ("in-place", "callee-allocated"):
        adapter, calls = _program_for_mode(monkeypatch, mode)
        jit = _Launching(adapter)
        program = CompiledProgram(jit)
        if mode == "callee-allocated":
            # A fake CUDA tensor cannot be passed to ``torch.full_like`` on a CPU build;
            # return a CPU stand-in to check that ``executable`` itself ran.
            def fake_exec(scalar, tensor, anchor, _calls=calls):
                _calls.append((scalar, tensor, anchor))
                return torch.zeros(2)

            adapter.executable = fake_exec
        program(3, cuda_tensor)
        assert jit.launched == [] and len(calls) == 1, mode


@pytest.mark.cuda_only("cuda-kernel")
def test_a_caller_allocated_program_runs_direct_on_current_cuda_device_and_defers_off_device(
    monkeypatch,
):
    """Caller-allocated and ``out_idx=[]`` programs launch ``executable`` directly on the
    current CUDA device, and defer to TileLang when the current device differs."""
    from tileops._kernels.kernel_base import CompiledProgram

    x = torch.ones(2, device="cuda")
    for mode in ("in-place", "single-output", "multi-output"):
        adapter, calls = _program_for_mode(monkeypatch, mode)
        jit = _Launching(adapter)
        program = CompiledProgram(jit)
        result = program(3, x)
        assert jit.launched == [] and len(calls) == 1, mode
        if mode == "in-place":
            assert result == []
        elif mode == "single-output":
            assert (
                isinstance(result, torch.Tensor)
                and result.device == x.device
                and result[0].item() == 0.0
            )
        else:
            assert (
                isinstance(result, list)
                and all(t.device == x.device for t in result)
                and [t[0].item() for t in result] == [0.0, 1.0]
            )

        with monkeypatch.context() as patched:
            patched.setattr(torch._C, "_cuda_getDevice", lambda: x.device.index + 1)
            assert program(3, x) == "launched by TileLang", mode
            assert len(calls) == 1, mode


def test_a_compiled_program_sizes_a_dynamic_output_from_the_input_binding_it(monkeypatch):
    """An output extent a dynamic symbol names is the input extent that binds the symbol, read
    on each launch."""
    from tileops._kernels.kernel_base import CompiledProgram

    adapter = _tvm_ffi_adapter(
        monkeypatch,
        result_idx=[1],
        params=[_param(["rows", 2])] * 2,
        executable=lambda x, y: y.copy_(x * 2),
        dynamic_symbolic_map={"rows": (0, 0, 0, 1)},
    )
    program = CompiledProgram(SimpleNamespace(adapter=adapter))
    assert program.adapter is adapter, "launched through TileLang, not its executable"
    for rows in (3, 5):
        assert program(torch.ones(rows, 2)).tolist() == [[2.0, 2.0]] * rows


def test_a_compiled_program_with_no_tensor_inputs_uses_current_device(monkeypatch):
    """A launch without tensor inputs allocates every output, static or sized by a scalar, on
    ``current_device()``, and on the CPU without an accelerator."""
    from tileops._kernels import kernel_base

    def program(*shapes):
        adapter = _tvm_ffi_adapter(
            monkeypatch,
            result_idx=list(range(1, 1 + len(shapes))),
            params=[None, *map(_param, shapes)],
            executable=lambda rows, *outputs: [t.fill_(rows) for t in outputs],
            dynamic_symbolic_map={"rows": (2, 0, None, None)},
        )
        return kernel_base.CompiledProgram(SimpleNamespace(adapter=adapter))

    static, dynamic = program([2]), program(["rows"], [2])
    for rows, device in ((4, None), (3, torch.device("meta"))):
        monkeypatch.setattr(kernel_base, "current_device", lambda device=device: device)
        outputs = [static(rows), *dynamic(rows)]
        assert [tuple(t.shape) for t in outputs] == [(2,), (rows,), (2,)]
        assert {t.device.type for t in outputs} == {"cpu" if device is None else "meta"}
        assert device is not None or all((t == rows).all() for t in outputs)


def test_a_program_evicted_by_newer_launch_facts_is_compiled_again():
    """A generation holds a bounded number of programs: past it the oldest is dropped and
    compiled again on its next launch."""
    kernel = _Scaling()
    for rows in range(1, 100):
        kernel(torch.ones(rows))
    compiled = len(kernel.compiled)
    kernel(torch.ones(99))
    assert len(kernel.compiled) == compiled
    assert kernel(torch.ones(1)).tolist() == [2] and len(kernel.compiled) == compiled + 1


class _BuiltAtLaunch(_Scaling):
    """Builds its program, and exposes it to tuning, at its first launch."""

    def __init__(self) -> None:
        super().__init__()
        self.kernel = None

    def _compile(self, cfg: dict, rows: int):
        self.kernel = object()
        return super()._compile(cfg, rows)


@pytest.mark.parametrize("kernel_type", [_Scaling, _BuiltAtLaunch])
def test_a_request_whose_tuning_raised_can_be_made_again(kernel_type):
    """A tuning that raises, now or deferred to the launch, lets the next request tune again."""
    kernel, one = kernel_type(), torch.ones(1)
    kernel.tune_jit_kernel = _raising
    with pytest.raises(RuntimeError, match="build failed"):
        kernel.request_tune()
        kernel(one)
    del kernel.tune_jit_kernel
    kernel.request_tune()
    assert kernel.config == {"scale": 3} and kernel(one).tolist() == [3]


def test_a_build_that_raises_leaves_the_kernel_handle_as_it_was():
    """A build that raises leaves ``self.kernel`` as it was, absent included."""
    kernel = _Scaling()
    held = kernel.kernel

    def points_then_raises(cfg, rows):
        kernel.kernel = "the failed build's program"
        raise RuntimeError("the build failed")

    with pytest.raises(RuntimeError, match="build failed"):
        kernel.program(points_then_raises, 1)
    assert kernel.kernel is held
    del kernel.kernel
    with pytest.raises(RuntimeError, match="build failed"):
        kernel.program(points_then_raises, 2)
    assert "kernel" not in kernel.__dict__
