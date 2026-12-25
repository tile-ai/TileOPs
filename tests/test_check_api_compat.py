"""Unit tests for the compatibility rules of ``scripts/ci/check_api_compat.py``."""

import pytest

from scripts.ci import check_api_compat

pytestmark = [pytest.mark.smoke, pytest.mark.structural]


def _f(*params):
    return {"f": {"kind": "function", "params": [list(p) for p in params]}}


def _p(name, kind="POSITIONAL_OR_KEYWORD", default=None):
    return (name, kind, default)


A, B = _p("a"), _p("b")
EPS = _p("eps", "KEYWORD_ONLY", "1e-06")


@pytest.mark.parametrize(
    "old, new",
    [
        (_f(A), _f(A, EPS)),
        (_f(A), _f(A, _p("b", default="0"))),
        (_f(A), _f(_p("a", default="0"))),
        (_f(_p("a", "POSITIONAL_ONLY")), _f(_p("x", "POSITIONAL_ONLY"))),
        (_f(_p("args", "VAR_POSITIONAL")), _f(_p("rest", "VAR_POSITIONAL"))),
        (_f(_p("kw", "VAR_KEYWORD")), _f(_p("options", "VAR_KEYWORD"))),
        (_f(A, _p("b", "KEYWORD_ONLY")), _f(A, B)),
    ],
    ids=[
        "new-keyword-with-default",
        "new-trailing-positional-with-default",
        "required-gains-default",
        "positional-only-renamed",
        "var-positional-renamed",
        "var-keyword-renamed",
        "keyword-only-widened",
    ],
)
def test_a_change_every_old_call_survives_passes(old, new):
    assert check_api_compat.breaks(old, new) == []


@pytest.mark.parametrize(
    "old, new, reason",
    [
        (_f(A), {}, "removed"),
        (_f(A), {"f": {"kind": "class", "params": []}}, "is now a class"),
        (_f(A, B), _f(_p("x", default="0"), A, B), "slot 0 was `a`"),
        (_f(A, EPS), _f(A), "keyword parameter `eps` removed"),
        (_f(A, EPS), _f(A, _p("eps", "KEYWORD_ONLY", "1e-05")), "default changed"),
        (_f(A, _p("b", default="0")), _f(A, B), "is required"),
        (_f(A), _f(A, _p("w", "KEYWORD_ONLY")), "is required"),
        (_f(A, _p("args", "VAR_POSITIONAL")), _f(A), "`*args` removed"),
        (_f(A, B), _f(A), "slot 1) removed"),
        (_f(A, EPS), _f(A, _p("eps", "POSITIONAL_ONLY", "1e-06")), "keyword parameter `eps`"),
    ],
    ids=[
        "name-removed",
        "kind-changed",
        "positional-inserted-before",
        "keyword-removed",
        "default-changed",
        "optional-became-required",
        "new-required-keyword",
        "var-positional-removed",
        "positional-removed",
        "keyword-narrowed-to-positional-only",
    ],
)
def test_a_change_that_breaks_an_old_call_is_reported(old, new, reason):
    found = check_api_compat.breaks(old, new)
    assert any(reason in line for line in found), found


def test_a_property_losing_its_setter_breaks():
    old = {"C.p": {"kind": "settable property"}}
    assert check_api_compat.breaks(old, {"C.p": {"kind": "property"}}) == [
        "C.p: was a settable property, is now a property"
    ]


def test_a_required_parameter_made_keyword_only_breaks_only_positional_calls():
    found = check_api_compat.breaks(_f(A), _f(_p("a", "KEYWORD_ONLY")))
    assert found == ["f: positional parameter `a` (slot 0) removed"]


def test_an_op_member_that_falls_back_to_op_is_not_removed():
    method = {"kind": "method", "params": [["self", "POSITIONAL_OR_KEYWORD", None]]}
    old = {"m.XOp": {"kind": "class", "op": True}, "m.XOp.roof_key": method}
    new = {"m.XOp": {"kind": "class", "op": True}, "tileops.authoring.Op.roof_key": method}
    assert check_api_compat.breaks(old, new) == []
    del new["tileops.authoring.Op.roof_key"]
    assert check_api_compat.breaks(old, new) == ["m.XOp.roof_key: removed"]


def test_a_dataclass_field_is_a_member():
    import dataclasses

    @dataclasses.dataclass(frozen=True, kw_only=True)
    class Facts:
        arch: int

    Facts.__module__ = "tileops._probe"
    assert "Facts.arch" in check_api_compat._class_members("Facts", Facts)


def test_an_allowlisted_break_is_skipped_and_a_stale_entry_is_reported():
    allowed = check_api_compat.load_allowlist(
        "# reviewed in this release\n\nf: removed\ng: removed\n"
    )
    assert allowed == ["f: removed", "g: removed"]
    found, stale = check_api_compat.allow(["f: removed", "h: removed"], allowed)
    assert found == ["h: removed"]
    assert stale == ["g: removed"]


def test_a_model_class_and_its_inherited_members_are_described():
    described = check_api_compat.describe()
    assert described["tileops.models.qwen3_8.Qwen3_8ForCausalLM"]["kind"] == "class"
    assert "tileops.models.qwen3_8.Qwen3_8ForCausalLM.from_pretrained" in described
    assert "tileops.models.qwen3_8.Qwen3_8Config.hidden_size" in described
    assert described["tileops.trace.trace"]["kind"] == "instance"
    assert described["tileops.trace.trace.enable"]["kind"] == "method"
    assert described["tileops.trace.trace.enabled"]["kind"] == "property"


def test_a_noncallable_tileops_instance_exposes_its_members(monkeypatch):
    import importlib
    import types

    class _Namespace:
        @property
        def enabled(self) -> bool:
            return False

        def enable(self, output: str = "debug") -> None:
            pass

    _Namespace.__module__ = "tileops._probe"
    fake_mod = types.SimpleNamespace(__all__=["LIMIT", "probe"], LIMIT=768, probe=_Namespace())

    monkeypatch.setattr(check_api_compat, "MODULES", ("tileops._probe",))
    monkeypatch.setattr(check_api_compat, "_model_modules", lambda: ())
    import tileops

    monkeypatch.setattr(tileops, "_FAMILIES", ())
    real_import = importlib.import_module
    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda name: fake_mod if name == "tileops._probe" else real_import(name),
    )

    described = check_api_compat.describe()
    assert described["tileops._probe.LIMIT"] == {"kind": "value"}
    assert described["tileops._probe.probe"] == {"kind": "instance"}
    assert described["tileops._probe.probe.enabled"] == {"kind": "property"}
    assert described["tileops._probe.probe.enable"] == {
        "kind": "method",
        "params": [["output", "POSITIONAL_OR_KEYWORD", "'debug'"]],
    }
    broken = dict(described)
    broken["tileops._probe.probe.enable"] = {
        "kind": "method",
        "params": [["output", "POSITIONAL_OR_KEYWORD", "'other'"]],
    }
    assert check_api_compat.breaks(described, broken) == [
        "tileops._probe.probe.enable: parameter `output` default changed from 'debug' to 'other'"
    ]


@pytest.mark.parametrize(
    "old, new, reason",
    [
        (
            _f(_p("a", "POSITIONAL_ONLY", "0")),
            _f(_p("x", "POSITIONAL_ONLY", "1")),
            "default changed from 0 to 1",
        ),
        (
            _f(_p("a", "POSITIONAL_ONLY", "0")),
            _f(_p("x", "POSITIONAL_OR_KEYWORD", "1")),
            "default changed from 0 to 1",
        ),
        (
            _f(_p("a", "POSITIONAL_ONLY", "0")),
            _f(_p("x", "POSITIONAL_ONLY")),
            "default changed from 0 to no default",
        ),
    ],
    ids=[
        "positional-only-renamed-default-changed",
        "positional-only-renamed-widened-default-changed",
        "positional-only-renamed-default-removed",
    ],
)
def test_a_renamed_positional_only_parameter_still_checks_its_default(old, new, reason):
    found = check_api_compat.breaks(old, new)
    assert any(reason in line for line in found), found


def test_a_renamed_positional_only_parameter_with_same_default_passes():
    old = _f(_p("a", "POSITIONAL_ONLY", "0"))
    assert check_api_compat.breaks(old, _f(_p("x", "POSITIONAL_ONLY", "0"))) == []
    assert check_api_compat.breaks(old, _f(_p("x", "POSITIONAL_OR_KEYWORD", "0"))) == []
