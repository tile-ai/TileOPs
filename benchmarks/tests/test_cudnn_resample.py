"""Unit tests for descriptor lifecycle management in ``benchmarks.cudnn_resample``."""

import ctypes

import pytest
import torch

from benchmarks import cudnn_resample as cr

pytestmark = pytest.mark.smoke


class _FakeCudnnLib:
    """In-memory cuDNN v9 backend C-API mock that catches double-frees, UAF, and leaks."""

    def __init__(
        self,
        *,
        heur_counts: dict[int, int] | None = None,
        finalize_plan_statuses: list[int] | None = None,
        workspace_bytes: int = 0,
        fail_get_heur_status: int | None = None,
        fail_workspace_status: int | None = None,
        fail_execute_status: int | None = None,
        fail_create_desc_type: int | None = None,
        fail_create_after: int = 0,
    ) -> None:
        self.heur_counts = heur_counts or {}
        self.finalize_plan_statuses = list(finalize_plan_statuses or [])
        self.workspace_bytes = workspace_bytes
        self.fail_get_heur_status = fail_get_heur_status
        self.fail_workspace_status = fail_workspace_status
        self.fail_execute_status = fail_execute_status
        self.fail_create_desc_type = fail_create_desc_type
        self.fail_create_after = fail_create_after

        self._next_id = 100
        self._create_counts: dict[int, int] = {}
        self.desc_types: dict[int, int] = {}
        self.live: set[int] = set()
        self.destroyed: list[int] = []
        self.double_frees: list[int] = []
        self.heur_mode_by_desc: dict[int, int] = {}
        self.handle_destroyed = False

    def cudnnBackendCreateDescriptor(self, desc_type: int, out_ptr) -> int:
        seen = self._create_counts.get(int(desc_type), 0)
        self._create_counts[int(desc_type)] = seen + 1
        if (
            self.fail_create_desc_type is not None
            and int(desc_type) == int(self.fail_create_desc_type)
            and seen >= self.fail_create_after
        ):
            return 1
        hid = self._next_id
        self._next_id += 1
        self.desc_types[hid] = int(desc_type)
        self.live.add(hid)
        out_ptr._obj.value = hid
        return cr._Status.SUCCESS

    def cudnnBackendDestroyDescriptor(self, desc: ctypes.c_void_p) -> int:
        hid = desc.value
        if hid not in self.live:
            self.double_frees.append(hid)
            return 1
        self.live.remove(hid)
        self.destroyed.append(hid)
        return cr._Status.SUCCESS

    def cudnnBackendSetAttribute(self, desc, attr: int, _atype: int, _count: int, arr) -> int:
        assert desc.value in self.live, f"use-after-free on descriptor {desc.value}"
        if attr == cr._Attr.ENGINEHEUR_MODE:
            self.heur_mode_by_desc[desc.value] = int(arr[0])
        return cr._Status.SUCCESS

    def cudnnBackendGetAttribute(
        self, desc, attr: int, _atype: int, _max_count: int, count_ptr, out_ptr
    ) -> int:
        assert desc.value in self.live, f"use-after-free on descriptor {desc.value}"
        if attr == cr._Attr.ENGINEHEUR_RESULTS:
            if self.fail_get_heur_status is not None:
                return self.fail_get_heur_status
            mode = self.heur_mode_by_desc[desc.value]
            count_ptr._obj.value = self.heur_counts.get(mode, 0)
            return cr._Status.SUCCESS
        if attr == cr._Attr.PLAN_WORKSPACE_SIZE:
            if self.fail_workspace_status is not None:
                return self.fail_workspace_status
            count_ptr._obj.value = 1
            out_ptr._obj.value = self.workspace_bytes
            return cr._Status.SUCCESS
        return cr._Status.SUCCESS

    def cudnnBackendFinalize(self, desc) -> int:
        assert desc.value in self.live, f"use-after-free on descriptor {desc.value}"
        if self.desc_types.get(desc.value) == cr._DescType.PLAN and self.finalize_plan_statuses:
            return self.finalize_plan_statuses.pop(0)
        return cr._Status.SUCCESS

    def cudnnBackendExecute(self, _handle, plan, varpack) -> int:
        assert plan.value in self.live, f"use-after-free on plan {plan.value}"
        assert varpack.value in self.live, f"use-after-free on varpack {varpack.value}"
        if self.fail_execute_status is not None:
            return self.fail_execute_status
        return cr._Status.SUCCESS

    def cudnnDestroy(self, _handle) -> int:
        self.handle_destroyed = True
        return cr._Status.SUCCESS


def _make_cudnn(lib: _FakeCudnnLib) -> cr._Cudnn:
    inst = cr._Cudnn.__new__(cr._Cudnn)
    inst._lib = lib
    inst.version = 92000
    inst.handle = ctypes.c_void_p(1)
    inst._owned = []
    return inst


def _release(monkeypatch: pytest.MonkeyPatch, inst: cr._Cudnn) -> None:
    monkeypatch.setattr(cr._Cudnn, "_instance", inst)
    cr._Cudnn._release()


def test_build_plan_destroys_rejected_and_unused_descriptors_exactly_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lib = _FakeCudnnLib(
        heur_counts={
            cr._HeurMode.A: 2,
            cr._HeurMode.INSTANT: 0,
            cr._HeurMode.FALLBACK: 3,
        },
        finalize_plan_statuses=[
            cr._Status.NOT_SUPPORTED,
            cr._Status.NOT_SUPPORTED,
            cr._Status.NOT_SUPPORTED,
            cr._Status.SUCCESS,
        ],
        workspace_bytes=256,
    )
    cudnn = _make_cudnn(lib)
    op_graph = cudnn.create(cr._DescType.OPGRAPH)

    plan, workspace = cudnn.build_plan(op_graph)

    assert workspace == 256
    assert plan.value in lib.live
    assert lib.double_frees == []
    # Only op_graph, 3 ENGINEHEUR descriptors, the winning ENGINECFG, and the winning PLAN live.
    assert len(lib.live) == 6
    assert len(cudnn._owned) == 6

    _release(monkeypatch, cudnn)
    assert lib.double_frees == []
    assert lib.live == set()
    assert cudnn._owned == []
    assert lib.handle_destroyed


def test_build_plan_when_all_modes_unsupported_has_no_double_free_or_leak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lib = _FakeCudnnLib(
        heur_counts={
            cr._HeurMode.A: 2,
            cr._HeurMode.INSTANT: 1,
            cr._HeurMode.FALLBACK: 2,
        },
        finalize_plan_statuses=[cr._Status.NOT_SUPPORTED] * 5,
    )
    cudnn = _make_cudnn(lib)
    op_graph = cudnn.create(cr._DescType.OPGRAPH)

    with pytest.raises(RuntimeError, match="no cuDNN engine supports"):
        cudnn.build_plan(op_graph)

    assert lib.double_frees == []
    assert len(lib.live) == len(cudnn._owned)

    _release(monkeypatch, cudnn)
    assert lib.double_frees == []
    assert lib.live == set()


def test_build_plan_clamps_out_of_range_returned_config_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lib = _FakeCudnnLib(
        heur_counts={cr._HeurMode.A: -3, cr._HeurMode.INSTANT: 24},
        finalize_plan_statuses=[cr._Status.NOT_SUPPORTED] * 15 + [cr._Status.SUCCESS],
        workspace_bytes=64,
    )
    cudnn = _make_cudnn(lib)
    op_graph = cudnn.create(cr._DescType.OPGRAPH)

    _plan, workspace = cudnn.build_plan(op_graph)
    assert workspace == 64
    assert lib.double_frees == []

    _release(monkeypatch, cudnn)
    assert lib.double_frees == []
    assert lib.live == set()


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"fail_get_heur_status": 7}, "heur results"),
        ({"heur_counts": {cr._HeurMode.A: 3}, "finalize_plan_statuses": [7]}, "finalize plan"),
        (
            {
                "heur_counts": {cr._HeurMode.A: 3},
                "finalize_plan_statuses": [cr._Status.SUCCESS],
                "fail_workspace_status": 7,
            },
            "workspace",
        ),
        (
            {"fail_create_desc_type": cr._DescType.ENGINECFG, "fail_create_after": 3},
            "create",
        ),
        (
            {
                "heur_counts": {cr._HeurMode.A: 3},
                "fail_create_desc_type": cr._DescType.PLAN,
                "fail_create_after": 0,
            },
            "create",
        ),
    ],
    ids=[
        "heur-results-error",
        "plan-finalize-error",
        "workspace-error",
        "cfg-create-error",
        "plan-create-error",
    ],
)
def test_build_plan_releases_ephemeral_descriptors_on_error(
    monkeypatch: pytest.MonkeyPatch, kwargs: dict, match: str
) -> None:
    lib = _FakeCudnnLib(**kwargs)
    cudnn = _make_cudnn(lib)
    op_graph = cudnn.create(cr._DescType.OPGRAPH)

    with pytest.raises(RuntimeError, match=match):
        cudnn.build_plan(op_graph)

    assert lib.double_frees == []
    assert len(lib.live) == len(cudnn._owned)

    _release(monkeypatch, cudnn)
    assert lib.double_frees == []
    assert lib.live == set()


def test_cudnn_pool_fn_destroys_varpack_on_success_and_execute_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lib = _FakeCudnnLib(
        heur_counts={cr._HeurMode.A: 2},
        finalize_plan_statuses=[cr._Status.SUCCESS],
        workspace_bytes=128,
    )
    cudnn = _make_cudnn(lib)
    monkeypatch.setattr(cr._Cudnn, "get", classmethod(lambda cls: cudnn))

    fn = cr.cudnn_pool_fn("max", (2, 2), (2, 2), (0, 0), ceil_mode=False)
    assert fn is not None
    x = torch.zeros((1, 1, 4, 4), dtype=torch.float32)

    y1 = fn(x)
    y2 = fn(x)
    assert y1.shape == (1, 1, 2, 2)
    assert y2.shape == (1, 1, 2, 2)
    assert lib.double_frees == []
    assert len(lib.live) == len(cudnn._owned)

    lib.fail_execute_status = 7
    with pytest.raises(RuntimeError, match="execute"):
        fn(x)

    assert lib.double_frees == []
    assert len(lib.live) == len(cudnn._owned)

    _release(monkeypatch, cudnn)
    assert lib.double_frees == []
    assert lib.live == set()
