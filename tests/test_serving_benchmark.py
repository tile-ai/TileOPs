"""Tests for scripts/serving: what makes an answer wrong, a time valid and a night slower, and
what the report and the snapshot say of a run that failed."""

import copy
import dataclasses
import json
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import date, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest

import scripts.serving.run as run_module
import scripts.serving.server as server_module
from scripts.serving.engine import Compile, Generation, Startup, TokenScores
from scripts.serving.report import full_report, headline
from scripts.serving.server import GpuReading
from scripts.serving.sglang_engine import SGLangEngine
from scripts.serving.snapshot import SNAPSHOT_FILE, collect, past_nights
from scripts.serving.summary import MAX_GAP, history_entry, judge, score_facts, summarize
from scripts.serving.targets import TARGETS
from scripts.serving.vllm_engine import VLLMEngine
from scripts.serving.workloads import CASES, SCENARIOS, Prompt, Tokenizer

pytestmark = pytest.mark.smoke

_TARGET = "sglang-qwen3.8-27b"


def _scores(gap=0.0):
    return TokenScores([-0.1, -1.0 - gap], [7, 9 if gap else 8], [-0.1, -1.0])


def _request(impl, index, tpot=10.0, **change):
    request = {
        "impl": impl,
        "scenario": "chat",
        "index": index,
        "phase": "repeat" if index else "first",
        "prompt_tokens": 100,
        "completion_tokens": 3,
        "cached_tokens": 0,
        "arrivals": [(50.0, 1), (50.0 + tpot, 2), (50.0 + 2 * tpot, 3)],
        "ttft_ms": 50.0,
        "e2e_ms": 50.0 + 2 * tpot,
        "output_ids": [7, 8, 8],
        "output_text": "a long answer",
        "compiled_kernels": 0 if index else 6,
        "compiles": [],
        "gpu_shared": False,
    } | change
    return request | judge(request, 100, 3)


def _result(tpot=10.0, gap=0.0, run_id="1", history=(), day=None):
    result = {
        "schema_version": 1,
        "run": {
            "target": _TARGET,
            "run_id": run_id,
            "started_at": f"{day or date.today()}T19:00:00Z",
            "stage": "done",
            "impl": None,
            "item": None,
            "status": "",
            "error": None,
        },
        "target": {
            "engine": "sglang",
            "engine_version": "1.0.1",
            "model": "Qwen3.8-27B",
            "dtype": "bfloat16",
            "gpu": "NVIDIA H200",
            "gpu_count": 1,
        },
        "environment": {"torch": "2.15.0"},
        "servers": [
            {
                "impl": "tileops",
                "command": ["serve"],
                "gpu_idle": True,
                "decode_used_graph": True,
                "ready_s": 290.0,
                "startup_compiled_kernels": 30,
                "startup_compile_s": 100.0,
            },
            {"impl": "native", "command": ["serve"]},
        ],
        "scenarios": [
            {
                "id": "chat",
                "version": 1,
                "prompt_tokens": 100,
                "output_tokens": 3,
                "input_text": "a long prompt",
            }
        ],
        "requests": [_request("tileops", i, tpot) for i in range(6)]
        + [_request("native", i, 2 * tpot) for i in range(6)],
        "cases": [
            {
                "id": "capital",
                "version": 1,
                "kind": "readable",
                "input_ids": [1, 2],
                "input_text": "What is the capital of France?",
                "output_ids": [7, 8],
                "output_text": "It is Paris.",
                "completion_tokens": 2,
                "max_new_tokens": 256,
                "ignore_eos": False,
                "expect": "Paris",
                "expect_found": True,
            }
        ],
        "scores": [
            {"case": "capital", **score_facts([7, 8], _scores(gap))},
            {"scenario": "chat", **score_facts([7, 8], _scores())},
        ],
    }
    result["summary"] = summarize(result, list(history))
    result["run"]["status"] = result["summary"]["status"]
    return result


def _past(n, tpot=10.0):
    return [
        history_entry(_result(tpot, run_id=f"p{i}", day=date.today() - timedelta(days=i + 1)))
        for i in reversed(range(n))
    ]


def test_a_near_tie_passes_and_a_wrong_token_is_located():
    near, wrong = _result(gap=MAX_GAP / 2), _result(gap=MAX_GAP * 2)
    assert near["summary"]["status"] == "pass"
    assert near["scores"][0]["not_top1"] == 1
    assert wrong["summary"]["status"] == "fail"
    assert wrong["scores"][0]["first_bad_token"] == 1
    # The times of a wrong model are kept and compared with nothing.
    assert wrong["summary"]["speedup"] == []
    assert history_entry(wrong)["perf"] == []


def test_a_missing_expected_answer_fails():
    result = _result()
    result["cases"][0]["expect_found"] = False
    assert summarize(result, [])["status"] == "fail"


@pytest.mark.parametrize(
    ("graph", "status", "text"),
    [(None, "error", "CUDA graph is unknown"), (False, "fail", "did not run from the CUDA graph")],
)
def test_answers_that_did_not_decode_from_the_graph_do_not_pass(graph, status, text):
    result = _result()
    result["servers"][0]["decode_used_graph"] = graph
    summary = summarize(result, [])
    assert summary["status"] == status
    assert text in headline(result | {"summary": summary})


def test_a_wrong_repeat_fails_the_scenario():
    result = _result()
    result["requests"][3] |= {"output_ids": [7, 9, 8], "output_text": "a wrong answer"}
    wrong = {"scenario": "chat", "index": 3, **score_facts([7, 9], _scores(MAX_GAP * 2))}
    result["scores"].insert(0, wrong)
    summary = summarize(result, [])
    assert (summary["status"], summary["scenarios"]) == ("fail", {"chat": "fail"})
    assert "a wrong answer" in full_report(result | {"summary": summary})


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"gpu_shared": True}, "gpu_shared"),
        ({"gpu_shared": None}, "telemetry_unknown"),
        ({"cached_tokens": 64}, "cache_hit"),
        ({"compiled_kernels": 1}, "compiled"),
        ({"completion_tokens": 2}, "wrong_length"),
        ({}, None),
    ],
)
def test_a_repeat_enters_the_statistics_only_when_nothing_disturbed_it(change, reason):
    request = _request("tileops", 1, **change)
    assert (request["valid"], request["invalid_reason"]) == (reason is None, reason)


def test_statistics_leave_out_the_first_request_and_need_enough_repeats():
    result = _result()
    tileops, native = result["summary"]["perf"]
    assert (tileops["n_valid"], tileops["first_compiled_kernels"]) == (5, 6)
    assert tileops["decode_tok_s"] == pytest.approx(100)
    assert result["summary"]["speedup"][0]["tpot"] == pytest.approx(2)
    for i in (1, 2, 3):
        result["requests"][i] = _request("tileops", i, gpu_shared=True)
    summary = summarize(result, [])
    assert summary["perf"][0]["n_valid"] == 2
    assert not summary["perf"][0]["eligible"]
    result["requests"] = [_request("tileops", i, gpu_shared=True) for i in range(6)]
    assert "no valid times" in headline(result | {"summary": summarize(result, [])})
    assert summary["speedup"] == []


def test_tokens_of_the_first_event_are_not_decoded_ones():
    request = _request("tileops", 1, arrivals=[(50.0, 2), (60.0, 3)])
    assert request["tpot_ms"] == 10.0


def test_a_grouped_delivery_has_no_token_latency():
    result = _result()
    result["requests"][1]["arrivals"] = [(50.0, 1), (70.0, 3)]
    assert summarize(result, [])["perf"][0]["itl_p99_ms"] is None


def test_a_slower_night_is_found_against_comparable_nights_only():
    slow = _result(tpot=12.0, history=_past(5))
    found = {(r["impl"], r["metric"]) for r in slow["summary"]["regressions"]}
    assert ("tileops", "tpot_ms") in found
    assert ("tileops", "ttft_ms") not in found
    assert _result(tpot=12.0, history=_past(4))["summary"]["regressions"] == []
    other = [copy.deepcopy(h) | {"comparable": "another engine version"} for h in _past(5)]
    assert _result(tpot=12.0, history=other)["summary"]["regressions"] == []


def test_a_regression_names_what_changed_in_the_stack():
    past = [h | {"stack": h["stack"] | {"torch": "2.14.0"}} for h in _past(5)]
    assert "torch 2.14.0 → 2.15.0" in full_report(_result(tpot=12.0, history=past))


def _cold(change):
    result = _result()
    result["servers"][0] |= change
    found = summarize(result, _past(5))["regressions"]
    return [(r["scenario"], r["metric"]) for r in found]


def test_a_costlier_cold_start_is_found():
    assert _cold({}) == []
    assert _cold({"startup_compiled_kernels": 31}) == [(None, "startup_compiled_kernels")]
    assert _cold({"ready_s": 300.0, "startup_compile_s": 130.0}) == [(None, "startup_compile_s")]
    # Another process slows the start but compiles nothing in it.
    assert _cold({"ready_s": 900.0, "startup_compiled_kernels": 31, "gpu_idle": False}) == [
        (None, "startup_compiled_kernels")
    ]


def test_a_failed_night_leaves_no_cold_start_to_compare_with():
    assert history_entry(_result(gap=MAX_GAP * 2))["cold_start"] == []


def test_different_answers_to_one_prompt_are_reported():
    result = _result()
    assert result["summary"]["unstable_scenarios"] == []
    result["requests"][3]["output_ids"] = [7, 8, 9]
    summary = summarize(result, [])
    assert summary["unstable_scenarios"] == ["chat"]
    assert summary["status"] == "pass"
    assert "different tokens: chat" in full_report(result | {"summary": summary})


def test_an_answer_that_changed_since_the_last_night_is_reported():
    assert _result()["summary"]["changed_outputs"] is None
    result, past = _result(), _past(2)
    assert summarize(result, past)["changed_outputs"]["ids"] == []
    result["cases"][0]["output_ids"] = [7, 9]
    summary = summarize(result, past)
    assert summary["changed_outputs"] == {"since": past[-1]["date"], "ids": ["capital"]}
    assert f"differ from {past[-1]['date']}: capital" in full_report(result | {"summary": summary})
    # A second run of the same day is the later one.
    again = history_entry(result) | {"date": past[-1]["date"], "run_id": "again"}
    assert summarize(result, [*past, again])["changed_outputs"]["ids"] == []


def test_kernels_a_first_request_starts_to_compile_are_found():
    past = _past(5)
    for night in past:
        for c in night["cold_start"]:
            if c["metric"] == "first_compiled_kernels":
                c["value"] = 0
    result = _result(history=past)
    (found,) = result["summary"]["regressions"]
    assert (found["scenario"], found["metric"]) == ("chat", "first_compiled_kernels")
    assert found["delta_pct"] is None
    assert "| 6.00 | 0.00 | new |" in full_report(result)


def test_compiles_are_read_from_the_log():
    log = """
2026-12-30 07:53:21  [TileLang:x:INFO] (kernel.py:142): TileLang begins to compile kernel `main` with `out_idx=[2]`
2026-12-30 07:53:25  [TileLang:x:INFO] (kernel.py:150): TileLang completes to compile kernel `main`
2026-12-30 07:53:26  [TileLang:x:INFO] (kernel.py:142): TileLang begins to compile kernel `gemv` with `out_idx=[-1]`
"""
    assert SGLangEngine().compiles(log) == [Compile("main", 4.0)]


def test_a_failed_run_does_not_hide_the_good_one_of_its_date():
    past = _past(5)
    failed = past[-1] | {"run_id": "again", "perf": [], "cold_start": []}
    assert _result(tpot=12.0, history=[*past, failed])["summary"]["regressions"]


def test_the_headline_claims_no_regression_only_after_a_comparison():
    assert "too few past nights" in headline(_result(history=_past(4)))
    assert "no regression found" in headline(_result(history=_past(5)))


def test_the_report_shows_inputs_and_outputs():
    report = full_report(_result())
    assert "What is the capital of France?" in report
    assert "It is Paris." in report
    assert "1.29×" in report


def _unfinished():
    result = _result()
    result["run"] |= {"stage": "start", "impl": "tileops", "error": "RuntimeError: exited"}
    result |= {"requests": [], "scores": []}
    del result["cases"][0]["output_ids"], result["cases"][0]["output_text"]
    result["summary"] = summarize(result, [])
    result["run"]["status"] = result["summary"]["status"]
    return result


def test_an_unfinished_run_says_where_it_stopped():
    result = _unfinished()
    assert result["run"]["status"] == "error"
    report = full_report(result, "last <line>")
    assert "tileops start: RuntimeError: exited" in report
    assert "last &lt;line&gt;" in report


def test_a_killed_run_still_has_a_headline():
    result = _unfinished() | {"summary": {}}
    assert "did not finish" in headline(result)
    assert "did not finish" in full_report(result)


@pytest.mark.parametrize("content", [None, '{"run": {"target"', '{"run": {}}'])
def test_a_target_without_a_readable_result_is_missing(tmp_path, content):
    if content is not None:
        (tmp_path / "result.json").write_text(content)
    assert [m["target"] for m in collect(tmp_path)["missing"]] == list(TARGETS)


def test_the_snapshot_holds_every_readable_target(tmp_path):
    for name, content in (("good", json.dumps(_result())), ("bad", '{"schema_version": 9}')):
        (tmp_path / name).mkdir()
        (tmp_path / name / "result.json").write_text(content)
    assert [m["target"] for m in collect(tmp_path)["missing"]] == ["vllm-qwen3.8-27b"]
    night = collect(tmp_path, [_TARGET])
    assert (len(night["results"]), night["missing"]) == (1, [])


def test_past_nights_are_read_from_the_commits_that_changed_the_file(tmp_path):
    def git(*args):
        identity = ["-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run(["git", "-C", str(tmp_path), *identity, *args], check=True)

    git("init", "-q")
    for run_id, other in (("1", "a"), ("2", "b"), (None, "c")):
        if run_id:
            night = {"results": [_result(run_id=run_id)]}
            (tmp_path / SNAPSHOT_FILE).write_text(json.dumps(night))
        (tmp_path / "meta.json").write_text(other)
        git("add", "-A")
        git("commit", "-qm", "night")
    assert [n["run_id"] for n in past_nights(tmp_path, _TARGET)] == ["1", "2"]
    assert past_nights(tmp_path, "another") == []


def test_a_summary_its_records_do_not_give_is_rejected(tmp_path):
    result = _result()
    result["scores"] = []
    (tmp_path / "result.json").write_text(json.dumps(result))
    assert collect(tmp_path)["results"] == []


class _CharTokenizer(Tokenizer):
    """One token per four characters, as real text has, and content of any length."""

    def __init__(self):
        self._pieces = []

    def encode(self, text):
        pieces = [text[i : i + 4] for i in range(0, len(text), 4)]
        self._pieces += pieces
        return list(range(len(self._pieces) - len(pieces), len(self._pieces)))

    def decode(self, ids):
        return "".join(self._pieces[i] for i in ids)

    def chat(self, messages):
        return "".join(f"<{m['role']}>{m['content']}" for m in messages) + "<assistant>"

    def content(self, paths):
        return "A line of a document.\n\n" * 20000


@pytest.mark.parametrize(("id_", "joint"), [("chat-short", "<user>"), ("chat-long", "\n\n")])
def test_a_scenario_prompt_has_its_length_and_question(id_, joint):
    scenario = SCENARIOS[id_]
    prompt = scenario.build(scenario, _CharTokenizer())
    assert len(prompt.ids) == scenario.prompt_tokens
    assert prompt.text.startswith(f"<user>{scenario.before}")
    assert prompt.text.endswith(f"{joint}{scenario.after}<assistant>")
    assert "A line of a document." in prompt.text


def test_the_needle_and_the_page_prompts_have_their_lengths():
    needle = CASES["needle-8k"].build(_CharTokenizer())
    assert len(needle.ids) == 8192
    assert needle.text.count(CASES["needle-8k"].expect) == 1
    assert needle.text.endswith("Answer with the code only.<assistant>")
    for engine, size in (("sglang", 64), ("vllm", 832)):
        cases = TARGETS[f"{engine}-qwen3.8-27b"].cases
        pages = [CASES[c].build(_CharTokenizer()) for c in cases if c.startswith("page-")]
        assert [len(p.ids) for p in pages] == [size - 1, size, size + 1]


class _Reply(BaseHTTPRequestHandler):
    """A stand-in engine: streams the server's ``events``, or answers its ``scores``."""

    def do_POST(self):
        self.server.request_body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(200)
        self.end_headers()
        for event in self.server.events:
            self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
        if self.server.scores:
            body = self.server.scores
            if self.path == "/generate":
                body = {"meta_info": body}
            self.wfile.write(json.dumps(body).encode())

    def log_message(self, *args):
        pass


def _event(tokens, finish=None):
    meta = {"completion_tokens": tokens, "prompt_tokens": 2, "cached_tokens": 0}
    meta["finish_reason"] = finish and {"type": finish}
    return {"output_ids": [5] * tokens, "text": "x" * tokens, "meta_info": meta}


@pytest.fixture
def replies():
    server = HTTPServer(("127.0.0.1", 0), _Reply)
    server.events, server.scores = [], None
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()


def _generate(server):
    return SGLangEngine().generate(server.server_port, [1, 2], 3, ignore_eos=True, timeout_s=10)


def test_a_streamed_reply_is_read_to_its_end(replies):
    replies.events = [_event(1), _event(3), _event(3, "length")]
    generation = _generate(replies)
    assert generation.output_ids == [5, 5, 5]
    assert [n for _, n in generation.arrivals] == [1, 3]


@pytest.mark.parametrize(
    "events", [[], [_event(1), _event(2)], [_event(2, "abort")], [{"error": "out of memory"}]]
)
def test_a_reply_that_breaks_off_is_an_error(replies, events):
    replies.events = events
    with pytest.raises(RuntimeError):
        _generate(replies)


def _scores_of(tokens):
    """SGLang's scores of *tokens*, after one unscored position. The first choice is the token
    plus 100, 0.5 more likely."""
    return {
        "input_token_logprobs": [[None, 1, None]] + [[-float(t), t, None] for t in tokens],
        "input_top_logprobs": [None] + [[[0.5 - t, t + 100, None]] for t in tokens],
    }


def test_scores_are_those_of_the_output_tokens(replies):
    replies.scores = _scores_of([3, 4])
    scores = SGLangEngine().score(replies.server_port, [1, 2], [3, 4], 10)
    assert scores == TokenScores([-3.0, -4.0], [103, 104], [-2.5, -3.5])


def test_scores_of_other_tokens_are_an_error(replies):
    replies.scores = _scores_of([3, 5])
    with pytest.raises(RuntimeError):
        SGLangEngine().score(replies.server_port, [1, 2], [3, 4], 10)


def test_a_score_that_is_not_finite_is_an_error(replies):
    replies.scores = _scores_of([3, float("nan")])
    replies.scores["input_token_logprobs"][-1][1] = 4
    with pytest.raises(RuntimeError, match="not finite"):
        SGLangEngine().score(replies.server_port, [1, 2], [3, 4], 10)


def test_startup_and_graph_use_are_read_from_the_log():
    engine = SGLangEngine()
    log = (
        "[2026-12-30 08:58:07 PID419] Load weight end. elapsed=12.81 s, type=Qwen3_5, "
        "avail mem=49.71 GB, mem usage=51.10 GB.\n"
        "[2026-12-30 08:58:09 PID419] KV Cache is allocated. dtype: torch.bfloat16, "
        "#tokens: 81920, K size: 2.50 GB, V size: 2.50 GB\n"
    )
    assert engine.startup(log) == Startup(12.81, 51.10, 5.0)
    assert engine.startup("") == Startup(None, None, None)
    decode = "Decode batch, #running-req: 1, cuda graph: {}, gen throughput (token/s): 0.04\n"
    assert engine.decode_used_graph(decode.format(True) * 2) is True
    assert engine.decode_used_graph(decode.format(True) + decode.format(False)) is False
    assert engine.decode_used_graph(log) is None


def test_vllm_selects_only_the_plugin_architecture(tmp_path):
    engine = VLLMEngine()
    target = TARGETS["vllm-qwen3.8-27b"]
    for impl in ("native", "tileops"):
        args = engine.command(tmp_path, 30000, target.server_args, impl=impl)
        overrides = json.loads(args[args.index("--hf-overrides") + 1])
        assert overrides.pop("head_dtype") == "float32"
        assert overrides == (
            {"architectures": ["TileOpsQwen3_8ForCausalLM"]} if impl == "tileops" else {}
        )
        assert bool(engine.environment(impl)["VLLM_PLUGINS"]) == (impl == "tileops")


def test_vllm_stream_counts_token_ids_and_checks_final_usage(replies):
    replies.events = [
        {"choices": [{"text": "a", "token_ids": [5]}]},
        {"choices": [{"text": "bc", "token_ids": [6, 7], "finish_reason": "length"}]},
        {
            "choices": [],
            "usage": {
                "completion_tokens": 3,
                "prompt_tokens": 2,
                "prompt_tokens_details": {"cached_tokens": 0},
            },
        },
    ]

    def generate():
        return VLLMEngine().generate(replies.server_port, [1, 2], 3, ignore_eos=True, timeout_s=10)

    reply = generate()
    assert reply.output_ids == [5, 6, 7] and reply.output_text == "abc"
    assert [n for _, n in reply.arrivals] == [1, 3]
    assert (reply.prompt_tokens, reply.cached_tokens) == (2, 0)
    replies.events.pop()
    with pytest.raises(RuntimeError, match="Incomplete"):
        generate()


def test_vllm_scores_first_and_last_generated_tokens(replies):
    choice = {
        "prompt_token_ids": [1, 2, 3, 4],
        "prompt_logprobs": [
            None,
            {"2": {"logprob": -0.8}},
            {"3": {"logprob": -1.2}, "5": {"logprob": -0.7}},
            {"4": {"logprob": -0.3}},
        ],
    }
    replies.scores = {"choices": [choice]}
    engine = VLLMEngine()
    scores = engine.score(replies.server_port, [1, 2], [3, 4], 10)
    assert scores == TokenScores([-1.2, -0.3], [5, 4], [-0.7, -0.3])
    assert replies.request_body["prompt"] == [1, 2, 3, 4]
    choice["prompt_token_ids"][-1] = 7
    with pytest.raises(RuntimeError, match="different prompt"):
        engine.score(replies.server_port, [1, 2], [3, 4], 10)


def test_vllm_uses_decode_runtime_stats_only():
    engine = VLLMEngine()
    log = "Capture sizes: [1]\n| 831 | 831 | 0 | NONE | 1 |\n"
    assert engine.decode_used_graph(log) is None
    log += "| 1 | 1 | 0 | FULL | 12 |\n"
    assert engine.decode_used_graph(log) is True
    assert engine.decode_used_graph(log + "| 1 | 1 | 0 | NONE | 2 |") is False


class _FakeEngine(SGLangEngine):
    """An engine whose server only writes a log, and whose answers need no server."""

    def __init__(
        self, fail_at=None, card=None, join_at=None, differ_at=None, native_compiles=False
    ):
        self.fail_at, self.differ_at = fail_at, differ_at
        self.card, self.join_at = card, join_at
        self.native_compiles = native_compiles
        self.sent = 0

    def version(self):
        return "0"

    def command(self, model_path, port, args, *, impl):
        script = (
            "import os, time\n"
            f"if {self.native_compiles} or os.environ['SGLANG_PLUGINS'] == 'tileops':\n"
            "    print('2026-12-30 07:53:25  TileLang completes to compile kernel `main`')\n"
            "    print('Decode batch, cuda graph: True')\n"
            "print('The server is fired up and ready to roll!')\n"
            "time.sleep(60)\n"
        )
        return [sys.executable, "-c", script]

    def decode_used_graph(self, log):
        return True

    def generate(self, port, ids, max_new_tokens, *, ignore_eos, timeout_s):
        last = [6] if self.sent == self.differ_at else [5]
        if self.sent == self.fail_at:
            os.kill(os.getpid(), signal.SIGTERM)
        if self.sent == self.join_at:
            self.card["used"] += 600.0
        self.sent += 1
        return Generation(
            output_ids=[5] * (max_new_tokens - 1) + last,
            output_text="Paris",
            arrivals=[(10.0 * i, i) for i in range(1, max_new_tokens + 1)],
            prompt_tokens=len(ids),
            cached_tokens=0,
            finish_reason="length",
        )

    def score(self, port, ids, output, timeout_s):
        n = len(output)
        return TokenScores([-0.1] * n, list(output), [-0.1] * n)


class _FakeSampler(server_module.GpuSampler):
    """A sampler that also reads the card when asked, however late its thread runs."""

    def since(self, start):
        self._samples.append((time.perf_counter(), server_module.read_gpu()))
        return super().since(start)


@pytest.fixture
def fake_run(tmp_path, monkeypatch):
    """Runs the target on a fake engine, with one scenario and one case. ``fake_run.card`` holds
    the memory in use on the card."""
    card = {"used": 1.0}
    (tmp_path / "models" / "Qwen3.8-27B").mkdir(parents=True)
    (tmp_path / "models" / "Qwen3.8-27B" / "config.json").write_text("{}")
    monkeypatch.setattr(run_module, "_environment", lambda: {"gpu": "NVIDIA H200"})
    monkeypatch.setattr(
        server_module, "read_gpu", lambda: GpuReading(card["used"], 140000.0, 1500.0)
    )
    monkeypatch.setattr(run_module, "read_gpu", server_module.read_gpu)
    monkeypatch.setattr(run_module, "_SETTLE_S", 0.0)
    monkeypatch.setattr(run_module, "GpuSampler", _FakeSampler)
    tokenizer = SimpleNamespace(encode=lambda text: [1] * 9, chat=lambda messages: "prompt")
    monkeypatch.setattr(run_module, "Tokenizer", lambda *args: tokenizer)
    scenario = SCENARIOS["chat-short"]
    prompt = Prompt([1] * scenario.prompt_tokens, "prompt")
    scenario = dataclasses.replace(scenario, build=lambda *args: prompt)
    monkeypatch.setitem(SCENARIOS, "chat-short", scenario)
    handler = signal.getsignal(signal.SIGTERM)

    def start(engine, model_root=tmp_path / "models"):
        target = dataclasses.replace(
            TARGETS[_TARGET], engine=engine, scenarios=("chat-short",), cases=("capital",)
        )
        monkeypatch.setitem(TARGETS, _TARGET, target)
        run_module.run_target(_TARGET, model_root, tmp_path / "out", "1", "abc", [])
        return json.loads((tmp_path / "out" / "result.json").read_text())

    start.card = card
    yield start
    signal.signal(signal.SIGTERM, handler)


def test_a_run_times_both_models_and_scores_every_answer(fake_run):
    result = fake_run(_FakeEngine())
    assert result["run"]["error"] is None
    assert result["run"]["status"] == "pass"
    assert len(result["requests"]) == 12
    assert [s.get("case") or s["scenario"] for s in result["scores"]] == ["capital", "chat-short"]
    assert [p["n_valid"] for p in result["summary"]["perf"]] == [5, 5]


def test_a_server_that_exits_before_it_is_ready_ends_the_run(fake_run):
    engine = _FakeEngine()
    engine.command = lambda *args, **kwargs: [sys.executable, "-c", "raise SystemExit(3)"]
    result = fake_run(engine)
    assert "exited with code 3" in result["run"]["error"]


def test_a_native_server_that_runs_the_tileops_model_is_an_error(fake_run):
    result = fake_run(_FakeEngine(native_compiles=True))
    assert result["run"]["status"] == "error"
    assert "does not run the native model" in result["run"]["error"]
    assert not result["scores"]


def test_every_distinct_output_of_a_scenario_is_scored(fake_run):
    result = fake_run(_FakeEngine(differ_at=4))
    scored = [s["index"] for s in result["scores"] if "scenario" in s]
    assert scored == [0, 4]


def _reasons(result, impl):
    return [r["invalid_reason"] for r in result["requests"] if r["impl"] == impl]


def test_a_card_that_empties_before_the_start_voids_no_time(fake_run, monkeypatch):
    readings = [None, GpuReading(600.0, 140000.0, 1500.0)]
    monkeypatch.setattr(run_module, "_wait_for_memory", lambda run: None)
    empty = run_module.read_gpu
    monkeypatch.setattr(run_module, "read_gpu", lambda: readings.pop(0) if readings else empty())
    assert _reasons(fake_run(_FakeEngine()), "tileops") == [None] * 6


def test_a_process_that_joins_voids_the_later_times(fake_run, monkeypatch):
    # The recheck after the server's stop would void them all.
    monkeypatch.setattr(run_module, "_recheck_card", lambda *args: None)
    monkeypatch.setattr(run_module, "_RELEASE_S", 0.0)
    result = fake_run(_FakeEngine(card=fake_run.card, join_at=3))
    assert _reasons(result, "tileops") == [None] * 3 + ["gpu_shared"] * 3


def test_a_process_that_joins_a_first_request_voids_every_time(fake_run, monkeypatch, tmp_path):
    monkeypatch.setattr(run_module, "_RELEASE_S", 0.0)
    result = fake_run(_FakeEngine(card=fake_run.card, join_at=0))
    assert _reasons(result, "tileops") == ["gpu_shared"] * 6
    assert "card_busy" in (tmp_path / "out" / "run.log").read_text()
    assert result["run"]["status"] == "pass"


def test_a_stop_during_a_card_reading_ends_the_run(monkeypatch):
    def stopped(*args, **kwargs):
        run_module._terminated()

    monkeypatch.setattr(server_module.subprocess, "run", stopped)
    with pytest.raises(RuntimeError):
        server_module.read_gpu()


def test_a_run_without_its_checkpoint_leaves_a_result(fake_run, tmp_path):
    result = fake_run(_FakeEngine(), tmp_path)
    assert result["run"]["status"] == "error"
    assert "Qwen3.8-27B" in result["run"]["error"]


def test_a_run_told_to_stop_records_where_and_stops_its_server(fake_run, monkeypatch):
    stopped = []
    stop = server_module.Server.stop
    monkeypatch.setattr(
        server_module.Server,
        "stop",
        lambda self: (stop(self), stopped.append(self._process.poll())),
    )
    result = fake_run(_FakeEngine(fail_at=2))
    assert result["run"]["status"] == "error"
    assert result["run"]["item"] == "chat-short request 2"
    assert len(result["requests"]) == 2
    assert stopped and stopped[0] is not None
