"""Descriptor lifetimes in ``benchmarks.cudnn_resample``, against a stand-in for libcudnn."""

import collections
import ctypes

import pytest
import torch

from benchmarks import cudnn_resample as cr

pytestmark = pytest.mark.smoke


class _Lib:
    """The backend calls of libcudnn over numbered descriptors. Each heuristics mode returns its
    *configs* engine configs, none by default, a plan finalizes with the next of *plan_statuses*,
    and every plan needs a workspace. Using a descriptor that is not live, destroying one twice
    included, fails."""

    def __init__(self, configs: dict[int, int], plan_statuses: list[int]) -> None:
        self.configs = configs
        self.plan_statuses = plan_statuses
        self.execute_status = cr._Status.SUCCESS
        self.live: dict[int, int] = {}
        self.modes: dict[int, int] = {}
        self.workspaces = 0
        self.created = 0
        self.handle_destroyed = False

    def cudnnBackendCreateDescriptor(self, desc_type, out) -> int:
        self.created += 1
        out._obj.value = self.created
        self.live[self.created] = desc_type
        return cr._Status.SUCCESS

    def cudnnBackendDestroyDescriptor(self, desc) -> int:
        del self.live[desc.value]
        return cr._Status.SUCCESS

    def cudnnBackendSetAttribute(self, desc, attr, _type, _count, values) -> int:
        assert desc.value in self.live
        if attr == cr._Attr.ENGINEHEUR_MODE:
            self.modes[desc.value] = values[0]
        self.workspaces += attr == cr._Attr.VARPACK_WORKSPACE
        return cr._Status.SUCCESS

    def cudnnBackendGetAttribute(self, desc, attr, _type, _count, got, out) -> int:
        assert desc.value in self.live
        if attr == cr._Attr.ENGINEHEUR_RESULTS:
            got._obj.value = self.configs.get(self.modes[desc.value], 0)
        elif attr == cr._Attr.PLAN_WORKSPACE_SIZE:
            out._obj.value = 256
        return cr._Status.SUCCESS

    def cudnnBackendFinalize(self, desc) -> int:
        plan = self.live[desc.value] == cr._DescType.PLAN
        return self.plan_statuses.pop(0) if plan else cr._Status.SUCCESS

    def cudnnBackendExecute(self, _handle, plan, varpack) -> int:
        assert plan.value in self.live and varpack.value in self.live
        return self.execute_status

    def cudnnDestroy(self, _handle) -> int:
        assert not self.live, "the handle went before its descriptors"
        self.handle_destroyed = True
        return cr._Status.SUCCESS


@pytest.fixture
def backend(monkeypatch):
    """Installs a ``_Cudnn`` over a ``_Lib`` of the given arguments and returns that library."""

    def install(*args) -> _Lib:
        cudnn = object.__new__(cr._Cudnn)
        cudnn._lib = _Lib(*args)
        cudnn.version = 92000
        cudnn.handle = ctypes.c_void_p(1)
        cudnn._owned = []
        monkeypatch.setattr(cr._Cudnn, "_instance", cudnn)
        return cudnn._lib

    return install


def _max_pool():
    return cr.cudnn_pool_fn("max", (2, 2), (2, 2), (0, 0), ceil_mode=False)


def test_a_pool_keeps_its_plan_and_frees_each_calls_varpack(backend):
    """Only FALLBACK yields configs. Its first plan is unsupported, the second serves every call
    with its workspace; a call, failed or not, leaves no descriptor behind, and the exit hook
    destroys the others once."""
    lib = backend({cr._HeurMode.FALLBACK: 2}, [cr._Status.NOT_SUPPORTED, cr._Status.SUCCESS])
    pool, x = _max_pool(), torch.zeros(1, 1, 4, 4)
    assert pool(x).shape == (1, 1, 2, 2)
    kept = collections.Counter(lib.live.values())
    assert kept[cr._DescType.PLAN] == 2 and kept[cr._DescType.VARPACK] == 0
    pool(x)
    assert lib.workspaces == 2
    lib.execute_status = 7
    with pytest.raises(RuntimeError, match="execute"):
        pool(x)
    assert collections.Counter(lib.live.values()) == kept
    cr._Cudnn._release()
    assert lib.handle_destroyed


def test_a_graph_no_engine_supports_is_refused(backend):
    """Every mode's configs are tried; the exit hook then destroys all descriptors once."""
    lib = backend(dict.fromkeys(cr._HeurMode, 1), [cr._Status.NOT_SUPPORTED] * 3)
    with pytest.raises(RuntimeError, match="no cuDNN engine supports"):
        _max_pool()(torch.zeros(1, 1, 4, 4))
    assert lib.plan_statuses == []
    cr._Cudnn._release()
    assert lib.handle_destroyed
