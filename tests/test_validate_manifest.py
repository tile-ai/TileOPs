"""Tests for scripts/validate_manifest.py (docs/design/manifest.md § Validation).

The signature, workload and roofline checks the validator renders are tested where they are
implemented (tests/test_manifest_signature.py, tests/test_manifest_workload.py). This file
covers what the script itself owns: the entry schema, `composition`, the class parity check,
the benchmark contract and the CLI scoping. The run over the real manifest is the preflight
`validate-manifest` job.
"""

import importlib.machinery
import sys
import textwrap
import types
from pathlib import Path

import pytest
import yaml

from scripts import validate_manifest as validator

pytestmark = [pytest.mark.smoke, pytest.mark.structural]

REPO_ROOT = Path(__file__).resolve().parent.parent


def _entry(**extra) -> dict:
    """A well-formed spec-only entry."""
    cases = yaml.safe_load((REPO_ROOT / "tests" / "manifest_cases.yaml").read_text())
    base = cases["entries"]["SiLUAndMulFwdOp"]
    return {
        "family": "elementwise",
        "status": "spec-only",
        **base,
        "roofline": {"flops": "6 * M * N"},
        **extra,
    }


def _parity(monkeypatch, cls, entry) -> list[str]:
    """The class parity errors of *entry* against *cls*, installed as ``tileops.probe``."""
    monkeypatch.setitem(sys.modules, "tileops.probe", types.SimpleNamespace(ProbeFwdOp=cls))
    errors, prefix = validator._parity_errors("ProbeFwdOp", entry), "[signature] ProbeFwdOp: "
    assert all(e.startswith(prefix) for e in errors), errors
    return [e.removeprefix(prefix) for e in errors]


def _write_manifest(tmp_path: Path, ops: dict) -> Path:
    path = tmp_path / "ops_manifest.yaml"
    path.write_text(yaml.safe_dump(ops))
    return path


class TestSchema:
    """Top-level fields and the key format."""

    def test_a_well_formed_entry_passes(self, tmp_path):
        path = _write_manifest(tmp_path, {"ProbeFwdOp": _entry()})
        errors, _ = validator.validate_manifest(manifest_path=path, repo_root=tmp_path)
        assert errors == [], errors

    def test_missing_unknown_and_mistyped_fields_are_reported(self):
        entry = _entry(status="done", surprise=1, workloads={})
        del entry["roofline"]
        errors = validator._schema_errors("ProbeFwdOp", entry, {"ProbeFwdOp"})
        assert errors == [
            "[schema] ProbeFwdOp: missing required field 'roofline'",
            "[schema] ProbeFwdOp: 'workloads' must be a list",
            "[schema] ProbeFwdOp: unknown field 'surprise'",
            "[schema] ProbeFwdOp: status must be 'implemented' or 'spec-only'",
        ], errors

    def test_a_non_mapping_entry_is_reported(self, tmp_path):
        path = _write_manifest(tmp_path, {"ProbeFwdOp": ["not", "an", "entry"]})
        errors, _ = validator.validate_manifest(manifest_path=path, repo_root=tmp_path)
        assert errors == ["[schema] ProbeFwdOp: entry must be a mapping"], errors

    def test_variant_words_precede_the_direction_suffix(self):
        errors = validator._key_format_errors("GroupNormFwdOpNoAffine", ())
        assert any("NoAffine" in e and "precede" in e for e in errors), errors

    def test_the_direction_suffix_is_required_beside_a_sibling(self):
        errors = validator._key_format_errors("SoftmaxOp", {"SoftmaxOp", "SoftmaxFwdOp"})
        assert any("direction suffix" in e and "SoftmaxFwdOp" in e for e in errors), errors

    def test_a_key_that_is_no_string_is_reported(self):
        entry = {"family": "probe"}
        assert validator._schema_errors(1, entry, {1: entry}) == [
            "[schema] 1: the key is not an op class name `<Name>FwdOp`"
        ]


class TestFamily:
    """`family` names a tileops module that exports an implemented entry's class."""

    def test_an_unknown_module_is_reported(self):
        errors = validator._family_errors("ProbeFwdOp", {"family": "missing"})
        assert errors == ["[schema] ProbeFwdOp: family 'missing' is not a tileops module"]

    def test_an_implemented_key_is_an_exported_class(self, monkeypatch):
        def DemoFwdOp():
            pass

        module = types.ModuleType("tileops.demo")
        module.__spec__ = importlib.machinery.ModuleSpec("tileops.demo", None)
        module.DemoFwdOp, module.__all__ = DemoFwdOp, ["DemoFwdOp"]
        monkeypatch.setitem(sys.modules, "tileops.demo", module)
        entry = {"family": "demo", "status": "implemented"}
        assert any(
            "does not export the class" in e for e in validator._family_errors("DemoFwdOp", entry)
        )


def test_the_schema_level_leaves_the_signature_unchecked(tmp_path):
    entry = _entry()
    entry["signature"]["outputs"]["output"]["shape"] = "[M, Q]"
    path = _write_manifest(tmp_path, {"ProbeFwdOp": entry})
    errors, _ = validator.validate_manifest(manifest_path=path, repo_root=tmp_path)
    assert any("'Q' is not declared" in e for e in errors), errors
    errors, _ = validator.validate_manifest(
        manifest_path=path, repo_root=tmp_path, levels=frozenset({"schema"})
    )
    assert errors == [], errors


def test_schema_does_not_import_reference_packages(monkeypatch, tmp_path):
    ref = "uninstalled_baseline.ops.forward"
    path = _write_manifest(tmp_path, {"ProbeFwdOp": _entry(ref_api=ref)})
    original = validator.importlib.import_module

    def import_module(name):
        assert not name.startswith("uninstalled_baseline"), name
        return original(name)

    monkeypatch.setattr(validator.importlib, "import_module", import_module)
    errors, _ = validator.validate_manifest(manifest_path=path, repo_root=tmp_path)
    assert errors == [], errors
    assert validator._ref_api_errors("ProbeFwdOp", "not a.path")


@pytest.mark.parametrize(
    "ref, diagnostic",
    [
        ("torch.Tensor.add", None),
        ("torch.nn.functional.missing_reference", "does not resolve"),
        ("uninstalled_baseline.ops.forward", "no prefix"),
        ("broken_baseline.forward", "missing_transitive_dependency"),
    ],
)
def test_refs_resolve_and_report_failures(monkeypatch, tmp_path, ref, diagnostic):
    original = validator.importlib.import_module

    def import_module(name):
        if name == "broken_baseline":
            raise ModuleNotFoundError("missing_transitive_dependency", name="dependency")
        return original(name)

    monkeypatch.setattr(validator.importlib, "import_module", import_module)
    path = _write_manifest(tmp_path, {"ProbeFwdOp": {"ref_api": ref}})
    errors, _ = validator.validate_manifest(manifest_path=path, levels=frozenset({"refs"}))
    if diagnostic is None:
        assert errors == [], errors
    else:
        assert len(errors) == 1 and errors[0].startswith("[refs] ProbeFwdOp:"), errors
        assert diagnostic in errors[0], errors


class TestComposition:
    """`composition`: uniquely named stages, each naming an entry or a `kernel_types` key."""

    @staticmethod
    def _errors(stages, kind="composite"):
        composition = {"kind": kind, "stages": stages}
        return validator._composition_errors("ProbeFwdOp", composition, {"AFwdOp"})

    def test_a_valid_composition_passes(self):
        stages = [{"name": "own", "kernel": "own"}, {"name": "a", "op": "AFwdOp", "optional": True}]
        assert self._errors(stages) == []

    def test_each_malformed_stage_is_reported(self):
        stages = [
            {"name": "a", "op": "MissingFwdOp"},
            {"name": "a", "kernel": "own", "op": "AFwdOp"},
            {"name": "b", "kernel": "own", "optional": "yes", "variants": []},
        ]
        assert self._errors(stages, kind="pipeline") == [
            "[schema] ProbeFwdOp: composition.kind must be one of ['composite'], got 'pipeline'",
            "[schema] ProbeFwdOp: composition.stages[0].op 'MissingFwdOp' is not a manifest entry",
            "[schema] ProbeFwdOp: composition.stages[1].name 'a' is declared twice",
            "[schema] ProbeFwdOp: composition.stages[1] must have exactly one of 'op' or 'kernel'",
            "[schema] ProbeFwdOp: composition.stages[2] has unknown keys ['variants']",
            "[schema] ProbeFwdOp: composition.stages[2].optional must be a bool",
        ]


def test_an_entry_is_held_to_its_constructor_and_forward(monkeypatch):
    """`__init__` takes `signature.params` then the policy suffix; `forward` the inputs."""

    class ProbeFwdOp:
        compile_op_names = ("tileops::probe_fwd",)

        def __init__(self, dim, *, tune=False, surprise=None):
            pass

        def forward(self, x=123, y=None):
            pass

    entry = {
        "family": "probe",
        "signature": {
            "params": {"dim": {"type": "int"}},
            "inputs": {
                "x": {"dtype": "T", "shape": "[M]"},
                "y": {"type": "Tensor | None", "default": None},
            },
        },
    }
    policy = "is not a signature or execution-policy parameter"
    assert _parity(monkeypatch, ProbeFwdOp, entry) == [
        "__init__ must end its policy parameters with *, target=None",
        f"__init__ parameter 'tune' {policy}",
        f"__init__ parameter 'surprise' {policy}",
        "forward 'x' must have no default",
    ]


def test_a_launch_parameter_is_admitted_only_where_the_class_names_it(monkeypatch):
    """`pdl` follows `target` where `launch_parameters` names it, keyword-only and `False`;
    a launch parameter other than `pdl` is refused."""
    entry = {
        "family": "probe",
        "signature": {"params": {"dim": {"type": "int"}}, "inputs": {"x": {"dtype": "T"}}},
    }

    def probe(launch, default):
        class ProbeFwdOp:
            compile_op_names = ("tileops::probe_fwd",)
            launch_parameters = launch

            def __init__(self, dim, *, target=None, pdl=default):
                pass

            def forward(self, x):
                pass

        return ProbeFwdOp

    assert _parity(monkeypatch, probe(("pdl",), False), entry) == []
    assert _parity(monkeypatch, probe((), False), entry) == [
        "__init__ parameter 'pdl' is not a signature or execution-policy parameter"
    ]
    assert _parity(monkeypatch, probe(("pdl",), None), entry) == [
        "__init__ launch parameter 'pdl' must be keyword-only, defaulting to False"
    ]

    class UnknownLaunchFwdOp:
        compile_op_names = ("tileops::probe_fwd",)
        launch_parameters = ("foo",)

        def __init__(self, dim, *, target=None, foo=False):
            pass

        def forward(self, x):
            pass

    assert _parity(monkeypatch, UnknownLaunchFwdOp, entry) == [
        "launch parameter 'foo' is not one of ['pdl']"
    ]


def _min_forward(self, x, min=0):
    pass


def _min_float_forward(self, x, min=0.0):
    pass


def _min_one_forward(self, x, min=1):
    pass


def _min_slot_forward(self, x, min=0, min__number=None):
    pass


@pytest.mark.parametrize(
    ("forward", "expected"),
    [
        pytest.param(_min_forward, [], id="matching-default"),
        pytest.param(_min_float_forward, ["forward 'min' must default to 0"], id="default-type"),
        pytest.param(_min_one_forward, ["forward 'min' must default to 0"], id="default-value"),
        pytest.param(
            _min_slot_forward,
            [
                "forward execution parameter 'min__number' takes the name of an operator "
                "slot of 'min'"
            ],
            id="slot-name",
        ),
    ],
)
def test_a_union_input_keeps_its_default_and_its_slot_names(monkeypatch, forward, expected):
    """A non-None `default` is matched in value and type; an execution parameter never takes
    the name of one of the input's operator slots."""

    class ProbeFwdOp:
        compile_op_names = ("tileops::probe_fwd",)

        def __init__(self, *, target=None):
            pass

    ProbeFwdOp.forward = forward
    entry = {
        "family": "probe",
        "signature": {
            "inputs": {
                "x": {"dtype": "T", "shape": "[M]"},
                "min": {
                    "type": "Number | Tensor | None",
                    "dtype": "T",
                    "shape": "[M]",
                    "default": 0,
                },
            },
        },
    }
    assert _parity(monkeypatch, ProbeFwdOp, entry) == expected


def _kw_only_probe(forward):
    """A class whose `forward` is *forward*, and an entry with one buffered output and an
    optional `kw_only` input `bias` after the positional `x`."""

    class ProbeFwdOp:
        compile_op_names = ("tileops::probe_fwd",)

        def __init__(self, *, target=None):
            pass

    ProbeFwdOp.forward = forward
    entry = {
        "family": "probe",
        "signature": {
            "inputs": {
                "x": {"dtype": "T", "shape": "[M]"},
                "bias": {
                    "dtype": "T",
                    "shape": "[M]",
                    "type": "Tensor | None",
                    "default": None,
                    "kw_only": True,
                },
            },
            "outputs": {"y": {"dtype": "T", "shape": "[M]", "buffer": "out"}},
        },
    }
    return ProbeFwdOp, entry


def _after_out(self, x, *, out=None, bias=None):
    pass


def _out_positional(self, x, out=None, *, bias=None):
    pass


def _left_positional(self, x, out=None, bias=None):
    pass


def _before_out(self, x, bias=None, out=None):
    pass


def _before_out_keyword(self, x, *, bias=None, out=None):
    pass


def _input_made_keyword(self, *, x, out=None, bias=None):
    pass


_BOTH_MISPLACED = [
    "forward parameter 2 must be 'out', keyword-only",
    "forward parameter 3 must be 'bias', keyword-only",
]


@pytest.mark.parametrize(
    ("forward", "expected"),
    [
        pytest.param(_after_out, [], id="kw-only-after-out"),
        pytest.param(
            _out_positional,
            ["forward parameter 2 must be 'out', keyword-only"],
            id="out-positional",
        ),
        pytest.param(_left_positional, _BOTH_MISPLACED, id="kw-only-left-positional"),
        pytest.param(_before_out, _BOTH_MISPLACED, id="kw-only-before-out"),
        pytest.param(_before_out_keyword, _BOTH_MISPLACED, id="kw-only-before-keyword-out"),
        pytest.param(
            _input_made_keyword,
            ["forward parameter 1 must be 'x', positional"],
            id="positional-input-made-keyword",
        ),
    ],
)
def test_a_kw_only_input_follows_out_keyword_only(monkeypatch, forward, expected):
    """`forward` takes the positional inputs, then after `*` `out`, then each `kw_only` input."""
    cls, entry = _kw_only_probe(forward)
    assert _parity(monkeypatch, cls, entry) == expected


def _required_out(self, x, *, out):
    pass


def _required_out_defaulted(self, x, *, out=None):
    pass


@pytest.mark.parametrize(
    ("forward", "expected"),
    [
        pytest.param(_required_out, [], id="keyword-only-without-default"),
        pytest.param(_required_out_defaulted, ["forward 'out' must have no default"], id="default"),
    ],
)
def test_a_required_out_input_is_keyword_only_without_default(monkeypatch, forward, expected):
    """An op that cannot allocate its output takes `out` as a required write-only input."""
    cls, entry = _kw_only_probe(forward)
    entry["signature"]["inputs"] = {
        "x": {"dtype": "T", "shape": "[M]"},
        "out": {"dtype": "T", "shape": "[M]", "mutated": True, "write_only": True, "kw_only": True},
    }
    entry["signature"]["outputs"] = {"y": {"dtype": "T", "shape": "[M]", "alias": "out"}}
    assert _parity(monkeypatch, cls, entry) == expected


@pytest.mark.parametrize(
    ("inputs", "expected"),
    [
        pytest.param(
            {"x": {}, "bias": {"type": "Tensor | None", "default": None, "kw_only": True}},
            [],
            id="optional-last",
        ),
        pytest.param({"x": {}, "bias": {"kw_only": True}}, [], id="required"),
        pytest.param(
            {"w": {"type": "Tensor | None", "default": None}, "out": {"kw_only": True}},
            [],
            id="required-buffer-out-after-an-optional-input",
        ),
        pytest.param(
            {
                "bias": {"type": "Tensor | None", "default": None, "kw_only": True},
                "w": {"type": "Tensor | None", "default": None},
            },
            [
                "inputs.w: a positional input may not follow the kw_only 'bias'; "
                "order every kw_only input last"
            ],
            id="before-a-positional-input",
        ),
        pytest.param(
            {"x": {}, "bias": {"type": "Tensor | None", "default": None, "kw_only": "yes"}},
            ["inputs.bias.kw_only: 'yes' is not a bool"],
            id="not-a-bool",
        ),
    ],
)
def test_a_kw_only_input_is_last(inputs, expected):
    entry = _entry()
    entry["signature"]["inputs"] = {
        n: {"dtype": "T", "shape": "[M]", **d} for n, d in inputs.items()
    }
    errors = validator._schema_errors("ProbeFwdOp", entry, {"ProbeFwdOp"})
    assert errors == [f"[schema] ProbeFwdOp: {e}" for e in expected], errors


def test_a_composition_is_held_to_the_class_declarations(monkeypatch):
    """`op` stages are `delegate_types` and `kernel` stages `kernel_types`, each in order."""

    class ProbeFwdOp:
        delegate_types = {"first": type("AFwdOp", (), {}), "second": type("BFwdOp", (), {})}
        kernel_types = {"own": object}

        def __init__(self, *, target=None):
            pass

        def forward(self):
            pass

    entry = {"family": "probe", "signature": {}}
    stages = [
        {"name": "own", "kernel": "own"},
        {"name": "first", "op": "AFwdOp"},
        {"name": "second", "op": "BFwdOp", "optional": True},
    ]
    entry["composition"] = {"kind": "composite", "stages": stages}
    assert _parity(monkeypatch, ProbeFwdOp, entry) == []
    entry["composition"]["stages"] = [stages[2], stages[1]]
    assert _parity(monkeypatch, ProbeFwdOp, entry) == [
        "composition op stages [('second', 'BFwdOp'), ('first', 'AFwdOp')] "
        "are not delegate_types [('first', 'AFwdOp'), ('second', 'BFwdOp')]",
        "composition kernel stages [] are not kernel_types ['own']",
    ]


def test_an_entry_decides_whether_its_class_names_compile_operators(monkeypatch):
    """`compile_op_names` is non-empty exactly for an entry without a composition."""

    class ProbeFwdOp:
        compile_op_names = ()

        def __init__(self, *, target=None):
            pass

        def forward(self, x):
            pass

    entry = {"family": "probe", "signature": {"inputs": {"x": {"dtype": "T", "shape": "[M]"}}}}
    assert _parity(monkeypatch, ProbeFwdOp, entry) == [
        "compile_op_names must be non-empty: the entry has no composition"
    ]
    ProbeFwdOp.compile_op_names = ("tileops::probe_fwd",)
    assert _parity(monkeypatch, ProbeFwdOp, entry) == []
    entry["composition"] = {"kind": "composite", "stages": []}
    assert _parity(monkeypatch, ProbeFwdOp, entry) == [
        "compile_op_names must be empty: the entry has a composition"
    ]


class TestBench:
    """A bench file takes its cases from the manifest and its roofline off the op.

    Which op the file benchmarks is a run-time fact, checked against a benchmark run by
    ``scripts/check_bench_coverage.py``, so no case here names an op.
    """

    @pytest.mark.parametrize(
        "text, expected",
        [
            (
                """\
                from tileops.validation import api as bench
                for case in bench.cases(OP):
                    bench.Runner(OP(), case).compare({})
                """,
                [],
            ),
            (
                """\
                from tileops.validation.api import Runner, cases
                for case in cases(OP):
                    Runner(OP(), case)
                """,
                [],
            ),
            (
                """\
                from tileops.validation import api as bench
                cases = bench.cases(OP)
                """,
                ["Runner"],
            ),
            (
                """\
                from tileops.validation import api as bench
                shapes = [(1024, 4096)]
                """,
                ["cases", "Runner"],
            ),
            ("def broken(\n", ["syntax error"]),
        ],
    )
    def test_the_contract_is_read_off_the_source(self, tmp_path, text, expected):
        bench_file = tmp_path / "bench_probe.py"
        bench_file.write_text(textwrap.dedent(text))
        errors = validator.check_benchmark("probe", str(bench_file), REPO_ROOT)
        assert len(errors) == len(expected), errors
        for substring, error in zip(expected, errors, strict=True):
            assert substring in error, errors


class TestCheckOp:
    """--check-op scopes the entry checks to one op."""

    def test_an_unknown_op_is_reported(self, tmp_path):
        path = _write_manifest(tmp_path, {"ProbeFwdOp": _entry()})
        errors, _ = validator.validate_manifest(
            manifest_path=path, repo_root=tmp_path, check_op="MissingFwdOp"
        )
        assert errors == ["--check-op: op 'MissingFwdOp' not found in manifest"], errors

    def test_other_ops_are_not_checked(self, tmp_path):
        path = _write_manifest(
            tmp_path, {"ProbeFwdOp": _entry(), "BrokenFwdOp": _entry(status="done")}
        )
        errors, _ = validator.validate_manifest(
            manifest_path=path, repo_root=tmp_path, check_op="ProbeFwdOp"
        )
        assert errors == [], errors

    def test_a_non_mapping_manifest_root_is_reported(self, tmp_path):
        path = tmp_path / "ops_manifest.yaml"
        path.write_text(yaml.safe_dump(["ProbeFwdOp"]))
        errors, _ = validator.validate_manifest(manifest_path=path, repo_root=tmp_path)
        assert any("top-level mapping" in e for e in errors), errors


# The test modules that register an op with `register_compile_contract`.
_EVIDENCE_MODULES = (
    "tests.ops.test_compile_boundary",
    "tests.ops.test_concat",
    "tests.ops.test_convolution",
    "tests.ops.test_elementwise_compile",
    "tests.ops.test_fused_qk_norm_rope",
    "tests.ops.test_gated_decode",
    "tests.ops.test_gated_stream_mean",
    "tests.ops.test_moe_compile",
    "tests.ops.test_merge_attention_states",
    "tests.ops.test_mla_paged",
    "tests.ops.test_ngram_hash",
    "tests.ops.test_mla_kv_cache_write",
    "tests.ops.test_paged_kv_cache_write",
    "tests.ops.test_pool",
    "tests.ops.test_paged_kv_cache_gather",
    "tests.ops.test_residual_stream_inject",
    "tests.ops.test_rms_norm",
)


class TestCompileContractRegistry:
    """Enforcement point for the compile contract.

    Must stay in this file: the always-on ``compile-contract-gate`` preflight job runs pytest
    on this file on a CPU runner.
    """

    def test_entries_with_a_compile_boundary_match_registered_evidence(self):
        """The implemented entries without a composition are exactly the ops with a registered
        cold ``fullgraph=True`` compile test; a broken registration or a typo'd op name surfaces
        as a set diff."""
        from tests.compile_contract import compile_contract_ops
        from tileops.manifest import load_manifest

        required = {
            name
            for name, entry in load_manifest().items()
            if entry.get("status") == "implemented" and not entry.get("composition")
        }
        registered = compile_contract_ops(_EVIDENCE_MODULES)
        assert required == registered, (
            f"evidence for an op without a compile boundary: {sorted(registered - required)}; "
            f"compile boundary without evidence: {sorted(required - registered)}"
        )
