"""Op construction, ``kernel_for``, kernel enumeration and tuned mode, and sub-ops held
through ``delegate_for``."""

import ast
import dataclasses
import importlib
import inspect
import sys
import textwrap
import types
from abc import abstractmethod
from pathlib import Path

import pytest
import torch
import yaml

from tileops._kernels.call_spec import CallSpec
from tileops._kernels.kernel_base import Kernel, KernelInterface
from tileops._ops.op_base import Op, prepare

pytestmark = pytest.mark.smoke


@dataclasses.dataclass(frozen=True)
class _Call(CallSpec):
    """What the doubles are built from: one build per ``key``, named by ``name``."""

    key: torch.dtype = torch.float16
    name: str = ""


class _FwdRecording(KernelInterface):
    """The place the doubles call their main kernel."""

    request = _Call

    @abstractmethod
    def forward(self) -> None:
        """Run nothing; the double exists to be built, enumerated and tuned."""


class _AuxRecording(KernelInterface):
    """A second place, so one ``key`` can name two entries that do not collide."""

    request = _Call

    @abstractmethod
    def forward(self) -> None:
        """Run nothing; the double exists to be built, enumerated and tuned."""


class _RecordingKernel(Kernel):
    """Kernel that records its name when tuned, so autotune order is visible."""

    devices = frozenset({"cpu"})
    # Per-test sinks, installed by ``_recording_kernels``.
    tuned: list = []
    builds: list = []
    role: str = "fwd"

    @classmethod
    def entry_for(cls, call: _Call):
        def factory():
            cls.builds.append((cls.role, call.key))
            return cls(call.name)

        return call.key, factory

    def __init__(self, name: str):
        super().__init__()
        self.name = name

    def forward(self):
        return None

    def autotune(self, warmup=25, rep=50):
        type(self).tuned.append(self.name)


def _recording_kernels(tuned: list, builds: list):
    """The two implementations one ``_SlottedOp`` instance runs, recording into *tuned*."""

    class Fwd(_RecordingKernel, _FwdRecording):
        role = "fwd"

    class Aux(_RecordingKernel, _AuxRecording):
        role = "aux"

    for cls in (Fwd, Aux):
        cls.tuned = tuned
        cls.builds = builds
    return Fwd, Aux


_GATED = yaml.safe_load((Path(__file__).parent / "manifest_cases.yaml").read_text())["entries"][
    "SiLUAndMulFwdOp"
]["signature"]


def _gated_op(name: str, forward, delegate_types=None) -> type:
    """An op on the gated activation's signature whose ``forward`` is *forward*."""
    from tileops._ops._signature_codegen import install

    def construct(self, *, target=None):
        Op.__init__(self, target=target)

    cls = type(
        name,
        (Op,),
        {"__init__": construct, "forward": forward, "delegate_types": delegate_types or {}},
    )
    install(cls, {"family": "probe", "signature": _GATED, "roofline": {"flops": "1"}})
    return cls


class TestConstruction:
    """``Op.__init__`` builds the instance state every base method reads."""

    def test_construction_builds_the_caches_and_sub_op_tables_empty(self):
        class KernellessOp(Op):
            def forward(self):
                return None

        op = KernellessOp(target="acme")
        assert op.target == "acme"
        assert op._installed_kernel_types == {} and op._keys_by_interface == {}
        for field in (
            "_entries_by_call",
            "_built_entries",
            "_target_kernels",
            "_delegates",
            "_delegate_stages",
            "_effect_branches",
        ):
            assert vars(op)[field] == {}, field

    def test_a_failed_binding_call_resets_the_binding_group_to_what_construction_built(self):
        op = _SlottedOp([])
        op._target_builder = None
        op.build("fwd", torch.float16, "fp16")
        op._target_kernels[("cpu",)] = object()
        held = op._delegates
        op._reset_binding()
        assert op.serving_target is None
        assert op._entries_by_call == op._built_entries == op._target_kernels == {}
        assert op._delegates is held


class _SlottedOp(Op):
    """Op whose forward-built kernels all go through ``kernel_for``."""

    interfaces = {"fwd": _FwdRecording, "aux": _AuxRecording}

    def __init__(self, tuned: list, *, target=None):
        self._tuned = tuned
        self.builds: list[tuple[str, object]] = []
        fwd, aux = _recording_kernels(tuned, self.builds)
        self.kernel_types = {"fwd": fwd, "aux": aux}
        super().__init__(target=target)

    def forward(self, *a, **kw):
        return None

    def build(self, role: str, key, name: str):
        return self.kernel_for(role, lambda: _Call(device=torch.device("cpu"), key=key, name=name))


class _CompositeOp(_SlottedOp):
    """A ``_SlottedOp`` that holds sub-ops under three stages."""

    delegate_types = {"stage": _SlottedOp, "first": _SlottedOp, "second": _SlottedOp}


class TestPrepare:
    """``prepare`` seals every op it is given, sub-ops included, or none."""

    def test_a_tuned_composite_seals_once_no_op_runs_a_target_or_awaits_tuning(self):
        tuned: list[str] = []

        class CompositeOp(_TunableOp):
            delegate_types = {"stage": _TunableOp}

        composite = CompositeOp(tuned)
        composite.request_tune()
        composite.delegate_for("stage", "held", tuned=tuned).build(torch.float16)
        targeted = _SlottedOp(tuned)
        targeted._target_kernels[("cpu",)] = object()
        with pytest.raises(RuntimeError, match="runs a target"):
            prepare([composite, targeted], [])
        pending = _SlottedOp(tuned)
        pending.build("fwd", torch.float16, "pending")._tune_pending = True
        with pytest.raises(RuntimeError, match="not finished tuning"):
            prepare([composite, pending], [])
        composite.delegate_for("stage", "before", tuned=tuned)
        assert prepare([composite], []) == 0
        assert tuned == ["torch.float16"]
        with pytest.raises(RuntimeError, match="builds no _TunableOp sub-op"):
            composite.delegate_for("stage", "after", tuned=tuned)

    def test_a_tuned_op_whose_kernel_tuning_raised_is_not_sealed(self):
        op = _SlottedOp([])
        failing = op.build("fwd", torch.float16, "failing")
        op.build("aux", torch.float16, "untuned")

        def fail(*args, **kwargs):
            raise RuntimeError("tuning failed")

        failing.autotune = fail
        with pytest.raises(RuntimeError, match="tuning failed"):
            op.request_tune()
        with pytest.raises(RuntimeError, match="not finished tuning"):
            prepare([op], [])
        op.build("fwd", torch.bfloat16, "unsealed")


class TestGetOrBuildKernel:
    """``Op.kernel_for`` is the single get-or-build in the Op layer."""

    def test_same_key_in_distinct_roles_does_not_collide(self):
        """An auxiliary kernel keyed by the same dtype is a second role."""
        op = _SlottedOp([])
        main = op.build("fwd", torch.float16, "main")
        aux = op.build("aux", torch.float16, "aux")
        assert main is not aux
        assert [key for _, key, _ in op._entries_built("aux")] == [torch.float16]

    def test_call_specs_that_keep_changing_hold_a_bounded_cache(self):
        """Distinct call specs of one build identity reuse its entry; the oldest specs go."""
        op = _SlottedOp([])
        for i in range(op._MAX_DISPATCHED_CALLS + 1):
            op.build("fwd", torch.float16, str(i))
        assert len(op._entries_by_call) == op._MAX_DISPATCHED_CALLS
        assert op.builds == [("fwd", torch.float16)]

    def test_built_entries_view_rejects_mutation(self):
        op = _SlottedOp([])
        op.build("fwd", torch.float16, "fp16")
        with pytest.raises(TypeError):
            op._entries_built("fwd")[torch.bfloat16] = object()


class TestIterKernels:
    """``Op.iter_kernels`` is the explicit enumeration ``request_tune`` runs over."""

    def test_yields_role_entries_including_bundles(self):
        tuned: list[str] = []

        @dataclasses.dataclass(frozen=True)
        class Entry:
            kernel: Kernel
            compute_dtype: torch.dtype

        op = _SlottedOp(tuned)
        fwd, aux = op._installed_kernel_types["fwd"], op._installed_kernel_types["aux"]
        fwd.entry_for = classmethod(lambda cls, call: (call.key, lambda: (cls("pre"), cls("bwd"))))
        aux.entry_for = classmethod(
            lambda cls, call: (call.key, lambda: Entry(cls("record"), torch.float32))
        )
        op.build("fwd", torch.float16, "pair")
        op.build("aux", torch.bfloat16, "entry")
        assert sorted(k.name for k in op.iter_kernels()) == ["bwd", "pre", "record"]

    def test_ignores_kernels_the_op_holds_outside_its_entries(self):
        """Enumeration is explicit: only kernels built through a role are enumerated."""
        tuned: list[str] = []
        op = _SlottedOp(tuned)
        op.some_other_attribute = op._installed_kernel_types["fwd"]("hidden")
        op.private_cache = {torch.float16: op._installed_kernel_types["fwd"]("private")}
        assert list(op.iter_kernels()) == []
        op.request_tune()
        assert tuned == []

    def test_descends_into_delegates(self):
        tuned: list[str] = []
        delegate = _SlottedOp(tuned)
        delegate.build("fwd", torch.float16, "delegate")

        composite = _CompositeOp(tuned)
        composite.delegate_for("stage", None, delegate)
        composite.build("fwd", torch.float16, "own")
        assert sorted(k.name for k in composite.iter_kernels()) == ["delegate", "own"]

    def test_deduplicates_a_kernel_shared_with_a_delegate(self):
        """A composite that caches the kernel its delegate built tunes it once."""
        tuned: list[str] = []
        delegate = _SlottedOp(tuned)
        shared = delegate.build("fwd", torch.float16, "shared")

        composite = _CompositeOp(tuned)
        composite._installed_kernel_types["fwd"].entry_for = classmethod(
            lambda cls, call: (call.key, lambda: shared)
        )
        composite.delegate_for("stage", None, delegate)
        composite.build("fwd", torch.float16, "shared")
        assert [k.name for k in composite.iter_kernels()] == ["shared"]


class TestAutotune:
    """``Op.request_tune`` tunes exactly what ``iter_kernels`` yields."""

    def test_request_tune_tunes_every_role_entry(self):
        tuned: list[str] = []
        op = _SlottedOp(tuned)
        op.build("fwd", torch.float16, "fp16")
        op.build("fwd", torch.bfloat16, "bf16")
        op.build("aux", torch.float16, "aux")

        op.request_tune()
        assert sorted(tuned) == ["aux", "bf16", "fp16"]

    def test_request_tune_reaches_a_delegates_kernels(self):
        tuned: list[str] = []
        delegate = _SlottedOp(tuned)
        delegate.build("fwd", torch.float16, "delegate")
        composite = _CompositeOp(tuned)
        composite.delegate_for("stage", None, delegate)
        composite.request_tune()
        assert tuned == ["delegate"]


class _TunableOp(_SlottedOp):
    """Op whose builds the dispatcher puts in tuned mode once ``request_tune()`` is asked."""

    def build(self, dtype):
        return super().build("fwd", dtype, str(dtype))


class TestTunedMode:
    """``request_tune()`` is a lifecycle decision, so it governs later builds too."""

    def test_a_kernel_built_after_request_tune_is_tuned_once_without_its_factory_reading_tune(self):
        """The build path tunes what a factory returns, and a second request changes nothing."""
        tuned: list[str] = []
        op = _SlottedOp(tuned)
        op.request_tune()  # nothing built yet
        assert tuned == []
        op.build("fwd", torch.float16, "fp16")
        op.request_tune()
        assert tuned == ["fp16"]

    def test_a_kernel_whose_program_is_built_at_launch_tunes_at_that_launch_once(self):
        tuned: list[str] = []

        class LaunchBuiltKernel(Kernel):
            autotune_configs = [{"threads": 128}]

            def forward(self):
                self.kernel = "program"

            def tune_jit_kernel(self, kernel, configs, warmup, rep, **kwargs):
                tuned.append(kernel)
                return types.SimpleNamespace(config={"threads": 128})

        kernel = LaunchBuiltKernel()
        kernel.request_tune()
        assert tuned == []
        kernel()
        kernel()
        assert tuned == ["program"]

    def test_a_delegate_built_after_request_tune_inherits_tuned_mode(self):
        tuned: list[str] = []

        class CompositeOp(_TunableOp):
            delegate_types = {"stage": _TunableOp}

        op = CompositeOp(tuned)
        op.request_tune()
        op.delegate_for("stage", "shared", tuned=tuned).build(torch.float16)
        assert tuned == ["torch.float16"]

    def test_a_delegate_given_after_request_tune_inherits_tuned_mode(self):
        tuned: list[str] = []
        op = _CompositeOp(tuned)
        op.request_tune()
        op.delegate_for("stage", None, _TunableOp(tuned)).build(torch.float16)
        assert tuned == ["torch.float16"]


class TestDelegateFor:
    """``Op.delegate_for`` is the single get-or-build for sub-ops."""

    def test_builds_the_declared_class_once_per_key_with_the_parents_policy(self):
        seen: list[dict] = []

        class DelegateOp(_SlottedOp):
            def __init__(self, *, width, target=None):
                super().__init__([], target=target)
                seen.append({"width": width, "target": target})

        class CompositeOp(_SlottedOp):
            delegate_types = {"stage": DelegateOp}

        op = CompositeOp([], target="acme")
        first = op.delegate_for("stage", 1, width=1)
        assert op.delegate_for("stage", 1, width=1) is first
        second = op.delegate_for("stage", 2, width=2)
        assert type(first) is DelegateOp and second is not first
        assert seen == [{"width": 1, "target": "acme"}, {"width": 2, "target": "acme"}]

    def test_enumerates_held_sub_ops_in_stage_order(self):
        op = _CompositeOp([])
        late, early = _SlottedOp([]), _SlottedOp([])
        op.delegate_for("second", None, late)
        op.delegate_for("first", None, early)
        assert op._held_delegates() == (early, late)
        assert list(op._walk_ops()) == [op, early, late]

    def test_a_call_that_fails_after_binding_resets_the_sub_ops(self):
        op = _CompositeOp([])
        delegate = op.delegate_for("stage", None, _SlottedOp([]))
        delegate._target_builder = None
        delegate.build("fwd", torch.float16, "fp16")
        op._reset_binding()
        assert delegate.serving_target is None and dict(delegate._entries_built("fwd")) == {}

    def test_a_call_that_fails_before_selecting_a_target_leaves_the_sub_ops_bound(self):
        op = _CompositeOp([])
        delegate = op.delegate_for("stage", None, _SlottedOp([]))
        delegate._target_builder = None
        entry = delegate.build("fwd", torch.float16, "fp16")

        def refuse(key, inputs, writes):
            raise ValueError("outside the signature")

        # The probe has no manifest signature, so its key and its check are stubbed.
        op._observe = lambda inputs, writes, execution: (None, None)
        op._resolve_plan = refuse
        with pytest.raises(ValueError, match="outside the signature"):
            op._execute((), {})
        assert delegate._target_builder is None
        assert list(delegate._entries_built("fwd").values()) == [entry]


class TestStages:
    """Every call a sub-op completes inside its parent's call is filed under one stage."""

    def test_a_sub_op_not_held_through_delegate_for_fails_the_parent_call(self):
        leaf_cls = _gated_op("ProbeStrayLeafFwdOp", lambda self, x: x[:, : x.shape[1] // 2] * 1)
        stray = leaf_cls()

        def forward(self, x):
            held = self.delegate_for("leaf", None)
            return stray(x) if self.stray else held(x)

        parent = _gated_op("ProbeStrayFwdOp", forward, {"leaf": leaf_cls})()
        parent.stray = False
        x = torch.ones(3, 8, dtype=torch.float16)
        parent(x)
        kept = parent.last_call
        parent.stray = True
        with pytest.raises(RuntimeError, match="not held through delegate_for"):
            parent(x)
        assert parent.last_call is kept

    def test_one_sub_op_is_held_under_one_stage_and_identity(self):
        op = _CompositeOp([])
        shared = _SlottedOp([])
        assert op.delegate_for("first", None, shared) is shared
        assert op.delegate_for("first", None, shared) is shared
        with pytest.raises(ValueError, match="already holds"):
            op.delegate_for("second", None, shared)
        with pytest.raises(ValueError, match="already holds"):
            op.delegate_for("first", 1, shared)


def test_no_abstract_op_class_is_instantiated_anywhere():
    """No line in src, tests or benchmarks calls an abstract Op class."""
    import pkgutil
    import re

    import tileops._ops as ops_pkg

    abstract = set()
    for module in pkgutil.walk_packages(ops_pkg.__path__, ops_pkg.__name__ + "."):
        try:
            mod = importlib.import_module(module.name)
        except Exception:  # a family whose kernels need a GPU-only import
            continue
        for obj in vars(mod).values():
            if (
                inspect.isclass(obj)
                and issubclass(obj, Op)
                and getattr(obj, "__abstractmethods__", None)
            ):
                abstract.add(obj.__name__)
    assert abstract, "no abstract Op classes resolved — the scan is not looking at the tree"

    root = Path(__file__).resolve().parents[1]
    offenders = []
    for path in (
        list((root / "src").rglob("*.py"))
        + list((root / "tests").rglob("*.py"))
        + list((root / "benchmarks").rglob("*.py"))
    ):
        for lineno, line in enumerate(path.read_text().splitlines(), 1):
            stripped = line.strip()
            if (
                stripped.startswith(("class ", "#", "*", '"'))
                or "import" in stripped
                or "``" in stripped  # prose naming a class, not a call
            ):
                continue
            for name in abstract:
                if re.search(rf"(?<![\w.]){name}\(", line):
                    offenders.append(f"{path.relative_to(root)}:{lineno} {name}")
    assert offenders == [], offenders


class _ExternalScaleFwdOp(Op):
    spec = {
        "family": "probe",
        "signature": {
            "forall": {"M": "Dim", "T": "DType[float32]"},
            "params": {"scale": {"type": "float"}},
            "inputs": {"x": {"dtype": "T", "shape": "[M]"}},
            "outputs": {"y": {"dtype": "T", "shape": "[M]"}},
        },
    }

    def __init__(self, scale: float = 2.0, *, target=None) -> None:
        self.scale = scale
        super().__init__(target=target)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale


class _PackedRowsFwdOp(Op):
    spec = {
        "family": "probe",
        "signature": {
            "forall": {"T": "Dim", "N": "Dim", "seq_lens": "Seq[Int]"},
            "params": {"validate_inputs": {"type": "bool", "default": False, "kw_only": True}},
            "inputs": {
                "x": {"dtype": "float32", "shape": "[T]"},
                # Declared before the tensor it copies.
                "cu_seqlens_cpu": {
                    "dtype": "int64",
                    "shape": "[N + 1]",
                    "device": "cpu",
                    "values": "prefix_sum(seq_lens)",
                },
                "cu_seqlens": {
                    "dtype": "int64",
                    "shape": "[N + 1]",
                    "values": "prefix_sum(seq_lens)",
                    "requires": ["prefix_offsets(T)"],
                },
            },
            "outputs": {"y": {"dtype": "float32", "shape": "[T]"}},
        },
    }

    def __init__(self, *, validate_inputs: bool = False, target=None) -> None:
        self.validate_inputs = validate_inputs
        super().__init__(target=target)

    def forward(self, x, cu_seqlens_cpu, cu_seqlens):
        return x.clone()


class TestOpOutsideTileops:
    def test_its_spec_gives_it_the_call_checks_and_output_shapes(self):
        from tileops._ops._signature_codegen import CheckError
        from tileops.authoring import SignatureCall

        op = _ExternalScaleFwdOp(3.0)
        assert op(torch.ones(4)).tolist() == [3.0] * 4
        assert isinstance(op.last_call, SignatureCall)
        assert op._infer_output_shapes((4,)) == {"y": (4,)}
        assert _ExternalScaleFwdOp.__manifest_param_names__ == ("scale",)
        assert all(name.startswith("tileops_ext::") for name in op.compile_op_names)
        with pytest.raises(CheckError):
            op(torch.ones(4, dtype=torch.float16))
        with pytest.raises(NotImplementedError, match="no roofline"):
            op.eval_roofline()

    @pytest.mark.parametrize(
        "spec, error, match",
        [
            ([("family", "probe")], TypeError, "is a list"),
            ({"family": "probe"}, ValueError, "missing field 'signature'"),
            ({**_ExternalScaleFwdOp.spec, "status": "implemented"}, ValueError, "'status'"),
            (
                {"family": "probe", "signature": {"outputs": {"y": {"dtype": "U", "shape": "[]"}}}},
                ValueError,
                "U",
            ),
        ],
    )
    def test_a_bad_spec_fails_when_the_class_is_created(self, spec, error, match):
        with pytest.raises(error, match=match):
            type("_BadSpecFwdOp", (Op,), {"spec": spec})

    def test_without_a_spec_it_constructs_and_fails_when_called(self):
        class RMSNormFwdOp(Op):
            """Shares an in-tree op's name, which binds it to nothing."""

            def forward(self, x):
                return x

        op = RMSNormFwdOp()
        assert RMSNormFwdOp.__manifest_param_names__ == ()
        with pytest.raises(TypeError, match="states no spec"):
            op(torch.ones(4))

    def test_it_cannot_subclass_an_op_of_tileops(self):
        from tileops.norm import RMSNormFwdOp

        with pytest.raises(TypeError, match="subclasses RMSNormFwdOp, an op of tileops"):
            type("_DerivedFwdOp", (RMSNormFwdOp,), {})

    def test_an_empty_call_still_checks_its_offsets(self):
        op = _PackedRowsFwdOp(validate_inputs=True)
        with pytest.raises(ValueError, match=r"^cu_seqlens\[-1\] must equal 0"):
            op(torch.ones(0), torch.tensor([0, 1]), torch.tensor([0, 1]))

    def test_a_copy_declared_first_is_checked_against_its_offsets(self):
        op = _PackedRowsFwdOp(validate_inputs=True)
        op(torch.ones(3), torch.tensor([0, 1, 3]), torch.tensor([0, 1, 3]))
        with pytest.raises(ValueError, match="^cu_seqlens_cpu must equal cu_seqlens"):
            op(torch.ones(3), torch.tensor([0, 2, 3]), torch.tensor([0, 1, 3]))

    def test_an_empty_call_still_refuses_an_unknown_target(self):
        from tileops.backend import UnknownTargetError

        op = _ExternalScaleFwdOp(target="no-such-target")
        with pytest.raises(UnknownTargetError, match="no-such-target"):
            op(torch.ones(0))


def _authored_members(cls: type) -> set[str]:
    """The names *cls*'s own source defines or assigns in its class body; members the
    manifest generates onto the class are not among them."""
    (node,) = ast.parse(textwrap.dedent(inspect.getsource(cls))).body
    names = set()
    for statement in node.body:
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(statement.name)
        elif isinstance(statement, ast.Assign):
            names.update(t.id for t in statement.targets if isinstance(t, ast.Name))
        elif isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name):
            names.add(statement.target.id)
    return names


def _in_tree_op_classes() -> set[type]:
    """Every op class tileops defines, with every in-tree class it inherits from below Op."""
    import tileops

    package = Path(tileops.__file__).resolve().parent

    def in_tree(cls: type) -> bool:
        # Classes tests define under a made-up `tileops.` module name have no source here.
        source = getattr(sys.modules.get(cls.__module__), "__file__", None)
        return source is not None and Path(source).resolve().is_relative_to(package)

    for family in tileops._FAMILIES:
        importlib.import_module(f"tileops.{family}")
    pending, ops = [Op], set()
    while pending:
        for sub in pending.pop().__subclasses__():
            if sub not in ops:
                ops.add(sub)
                pending.append(sub)
    ops = {cls for cls in ops if in_tree(cls)}
    assert len(ops) > 100, "the scan found too few op classes to be looking at the tree"
    return {
        base for cls in ops for base in cls.__mro__ if base not in (Op, object) and in_tree(base)
    }


def test_an_op_class_overrides_only_what_op_opens_to_subclasses():
    """No class an op of tileops inherits from replaces a mechanism of the Op base class."""
    # What the Op class docstring opens to subclasses: the constructor, `forward`, the declared
    # class attributes and the overridable hooks. This list and that docstring change
    # together. Every other member Op defines is the base class's mechanism.
    subclass_members = frozenset(
        {
            "__init__",
            "forward",
            "kernel_types",
            "interfaces",
            "delegate_types",
            "injected_parameters",
            "contraction_dtype_from",
            "dtype",
            "roof_key",
            "eval_roofline_read_bytes",
            "roofline_written_bytes",
            "roofline_data_terms",
        }
    )
    mechanism = _authored_members(Op) - subclass_members
    offenders = sorted(
        f"{cls.__module__}.{cls.__qualname__}.{name}"
        for cls in _in_tree_op_classes()
        for name in _authored_members(cls) & mechanism
    )
    assert not offenders, f"these classes replace Op mechanisms: {offenders}"


def test_no_op_module_reaches_into_what_op_keeps_to_itself():
    """Outside the base layer, no module of tileops._ops reads, calls or sets a private member
    of Op, or one the manifest generates onto an op class."""
    import tileops._ops as ops_pkg
    from tileops._ops._signature_codegen import PARAM_NAMES_ATTRIBUTE

    def private(name: str) -> bool:
        return name.startswith("_") and not name.startswith("__")

    classes = _in_tree_op_classes()
    # The generated param-names attribute, and the constant code names it by.
    owned = {name for name in dir(Op) if private(name)}
    owned |= {PARAM_NAMES_ATTRIBUTE, "PARAM_NAMES_ATTRIBUTE"}
    # What Op's methods keep on the instance.
    owned |= {
        node.attr
        for node in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(Op))))
        if isinstance(node, ast.Attribute)
        and isinstance(node.ctx, ast.Store)
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
        and private(node.attr)
    }
    # What the manifest generates onto each class: on the class, and not in its source.
    for cls in classes:
        owned |= {name for name in vars(cls) if private(name)} - _authored_members(cls)

    # The modules that are the base class and its generated code.
    base_layer = {"op_base.py", "_signature_codegen.py", "compile_boundary.py", "_aliasing.py"}
    root = Path(ops_pkg.__file__).resolve().parent
    offenders = []
    for path in sorted(root.rglob("*.py")):
        if path.parent == root and path.name in base_layer:
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            name = None
            if isinstance(node, ast.Attribute):
                name = node.attr
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in ("getattr", "setattr", "hasattr", "delattr")
                and len(node.args) > 1
                and isinstance(node.args[1], ast.Constant)
            ):
                name = node.args[1].value
            elif isinstance(node, ast.ImportFrom) and any(
                # The constant is how code names the generated param-names attribute.
                alias.name == "PARAM_NAMES_ATTRIBUTE"
                for alias in node.names
            ):
                name = PARAM_NAMES_ATTRIBUTE
            if name in owned:
                offenders.append(f"{path.relative_to(root)}:{node.lineno}: {name}")
    assert not offenders, f"these lines reach into Op's own state: {offenders}"
