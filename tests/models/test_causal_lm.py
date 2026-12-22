"""``CausalLM`` on a model whose forward body is plain tensor arithmetic."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tileops.models._causal_lm import CausalLM

pytestmark = pytest.mark.nightly

_VOCAB = 8


class _Model(CausalLM):
    """Logits that pick each token's id plus one, mod 8, each offset by the call's start
    position."""

    def __init__(self, max_seq_len: int = 16) -> None:
        self.config = SimpleNamespace(eos_token_id=-1)
        self.ops = SimpleNamespace(argmax=lambda logits: logits.argmax(-1))
        self.max_seq_len = max_seq_len
        self.device = torch.device("cpu")
        self.cuda_graph = True

    def _step(self, start_pos: int, seqlen: int) -> torch.Tensor:
        return torch.tensor([start_pos])

    def _run(self, ids: torch.Tensor, step: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.one_hot((ids[0] + 1) % _VOCAB, _VOCAB).float() + step


def test_a_decode_step_off_cuda_runs_eagerly(graph_calls):
    """With ``cuda_graph`` on, a model on the CPU decodes without capturing a graph."""
    model = _Model()
    model(torch.ones(1, 3, dtype=torch.long), 0)
    for pos in range(3, 6):
        logits = model(torch.full((1, 1), pos), pos)
        assert logits.argmax().item() == pos + 1 and logits.min().item() == pos
    assert not graph_calls


def test_forward_takes_one_request_in_order():
    """``forward`` refuses a batch, an empty call, a call at ``start_pos > 0`` before a
    prefill or out of order, and a sequence past ``max_seq_len``; a refused call leaves the
    request where it was."""
    model = _Model(max_seq_len=18)
    ids = torch.zeros(1, 19, dtype=torch.long)
    refused = [
        (ids[:, :4].expand(2, -1), 0, "batch of 2"),
        (ids[:, :0], 0, "at least one token"),
        (ids[:, :1], 4, "prefill at start_pos 0"),
    ]
    for step, pos, match in refused:
        with pytest.raises(ValueError, match=match):
            model(step, pos)
    model(ids[:, :10], 0)
    refused = [
        (ids, 0, "max_seq_len"),
        (ids[:, :1], 11, "continues at position 10"),
        (ids[:, :9], 10, "max_seq_len"),
    ]
    for step, pos, match in refused:
        with pytest.raises(ValueError, match=match):
            model(step, pos)
    model(ids[:, :3], 10)
    model(ids[:, :1], 13)


def test_generate_takes_the_argmax_until_eos():
    """``generate`` runs a prefill and one decode step per fed-back token, and stops after an
    EOS token, given as one id, as several, or by ``config.eos_token_id``."""
    model = _Model()
    forward, calls = model.forward, []
    model.forward = lambda *args: calls.append(args) or forward(*args)
    out = model.generate([1, 2, 3], 12, eos_token_id=-1)
    assert out == [4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7]
    assert len(calls) == 12, "a prefill and one decode step per fed-back token"
    assert model.generate([1, 2, 3], 12, eos_token_id=0) == [4, 5, 6, 7, 0]
    assert model.generate([1, 2, 3], 12, eos_token_id=[-1, 1]) == [4, 5, 6, 7, 0, 1]
    model.config.eos_token_id = 6
    assert model.generate([1, 2, 3], 12) == [4, 5, 6], "config.eos_token_id stops it"
    model.config.eos_token_id = (0, 6)
    assert model.generate([1, 2, 3], 12) == [4, 5, 6], "the second configured EOS stops it"


def test_generate_stops_when_the_sequence_fills_max_seq_len():
    """From a three-token prompt with ``max_seq_len`` 8 and no EOS, ``generate`` returns five
    tokens to fill its eight positions, none for ``max_new_tokens`` 0, and refuses a negative one."""
    model = _Model(max_seq_len=8)
    assert len(model.generate([1, 2, 3], 12, eos_token_id=-1)) == 5
    assert model.generate([1, 2, 3], 0) == []
    with pytest.raises(ValueError, match="max_new_tokens"):
        model.generate([1, 2, 3], -1)


class _Drafting(_Model):
    """A model with an MTP layer whose hidden state of a token is its id; a draft returns the
    hidden states it reads."""

    def __init__(self) -> None:
        super().__init__()
        self.mtp = object()
        self.graph_lengths = (1, 2)
        self._step_hidden = torch.zeros(2, dtype=torch.long)

    def _run(self, ids: torch.Tensor, step: torch.Tensor) -> torch.Tensor:
        self._keep_hidden(ids[0])
        return super()._run(ids, step)

    def _draft(self, ids: torch.Tensor, step: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
        return rows


def test_draft_runs_the_last_calls_positions_in_order():
    """``draft`` runs a request's positions in order, each once, within the last call, reading
    the hidden states that call kept, a prefill's own and a decode step's from the buffer its
    graphs write. It refuses a draft before any call and on a model without an MTP layer; a
    refused call leaves the drafts where they were."""
    model = _Drafting()
    ids = torch.arange(2, 14).view(1, -1)
    with pytest.raises(ValueError, match="follows a call"):
        model.draft(ids[:, :1], 0)
    model(ids[:, :5], 0)
    refused = [
        (ids[:, 2:6], 1, "continues at position 0, got 1"),
        (ids[:, 1:7], 0, "last call ran positions 0 to 4"),
        (ids[:, :0], 0, "one request's tokens"),
    ]
    for next_ids, pos, match in refused:
        with pytest.raises(ValueError, match=match):
            model.draft(next_ids, pos)
    assert model.draft(ids[:, 1:3], 0).tolist() == [2, 3]
    with pytest.raises(ValueError, match="continues at position 5"):
        model(ids[:, 6:7], 6)
    assert model.draft(ids[:, 3:6], 2).tolist() == [4, 5, 6]
    model(ids[:, 5:6], 5)
    assert model.draft(ids[:, 6:7], 5).tolist() == [7]
    model(ids[:, 6:9], 6)
    # Positions 7 and 8, which the call ran and no draft did, are past.
    model(ids[:, 9:10], 9)
    with pytest.raises(ValueError, match="continues at position 6, got 9"):
        model.draft(ids[:, 10:11], 9)
    with pytest.raises(ValueError, match="last call ran positions 9 to 9"):
        model.draft(ids[:, 7:8], 6)
    plain = _Model()
    plain(ids[:, :5], 0)
    with pytest.raises(ValueError, match="without its MTP layer"):
        plain.draft(ids[:, 1:6], 0)


def test_the_call_after_verify_starts_after_any_of_its_tokens():
    """``verify`` returns the logits of each of up to two tokens that continue a request; the
    next call may start after either, rolling the other back with the MTP layer's draft of it.
    A refused call, one that would roll a token back included, leaves the request and its drafts
    where they were."""
    model = _Drafting()
    ids = torch.arange(2, 14).view(1, -1)
    with pytest.raises(ValueError, match="up to 2 tokens, got 2 at position 0"):
        model.verify(ids[:, :2], 0)
    model(ids[:, :5], 0)
    model.draft(ids[:, 1:6], 0)
    with pytest.raises(ValueError, match="continues at position 5, got 4"):
        model.verify(ids[:, 4:6], 4)
    with pytest.raises(ValueError, match="up to 2 tokens, got 3 at position 5"):
        model.verify(ids[:, 5:8], 5)
    assert model.verify(ids[:, 5:7], 5).argmax(-1).tolist() == [0, 1]
    assert model.draft(ids[:, 6:8], 5).tolist() == [7, 8]
    refused = [
        (ids[:, 5:7], 5, "continues at position 7, got 5"),
        (ids[:, 8:10], 8, "continues at position 7, got 8"),
        (ids[:, 6:7].expand(2, -1), 6, "one request"),
    ]
    for tokens, pos, match in refused:
        with pytest.raises(ValueError, match=match):
            model.verify(tokens, pos)
    model.verify(ids[:, 7:9], 7)
    assert model.draft(ids[:, 8:10], 7).tolist() == [9, 10]
    model.verify(ids[:, 8:10], 8)
    with pytest.raises(ValueError, match="continues at position 8, got 9"):
        model.draft(ids[:, 10:11], 9)
    assert model.draft(ids[:, 9:10], 8).tolist() == [10]
    model(ids[:, 9:12], 9)
    with pytest.raises(ValueError, match="continues at position 12, got 10"):
        model(ids[:, 10:11], 10)
    plain = _Model()
    plain(ids[:, :5], 0)
    for call in (lambda: plain.verify(ids[:, 5:7], 5), lambda: plain.speculate([2, 3], 4)):
        with pytest.raises(ValueError, match="without its MTP layer"):
            call()


@pytest.mark.parametrize("tokens", [1, 2])
@pytest.mark.parametrize("failing", ["_run", "_draft"])
def test_a_call_or_draft_that_raises_ends_the_request(monkeypatch, failing, tokens):
    """After a continuing call or a draft of one or two tokens raises while it runs, the model
    refuses to continue the request or draft from it, and a prefill starts a new one."""
    model = _Drafting()
    ids = torch.arange(2, 14).view(1, -1)
    model(ids[:, :5], 0)
    model.draft(ids[:, 1:6], 0)
    pos = 5
    if failing == "_draft":
        model.verify(ids[:, 5 : 5 + tokens], 5)
        pos += tokens
    with monkeypatch.context() as patch:
        patch.setattr(model, failing, Mock(side_effect=RuntimeError("failed")))
        with pytest.raises(RuntimeError, match="failed"):
            if failing == "_draft":
                model.draft(ids[:, 6 : 6 + tokens], 5)
            else:
                model.verify(ids[:, 5 : 5 + tokens], 5)
    with pytest.raises(ValueError, match="needs a prefill"):
        model(ids[:, pos : pos + 1], pos)
    with pytest.raises(ValueError, match="follows a call"):
        model.draft(ids[:, 6 : 6 + tokens], 5)
    model(ids[:, :5], 0)
    model(ids[:, 5:6], 5)
