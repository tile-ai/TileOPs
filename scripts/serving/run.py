"""One target's run: serve TileOPs' model, then the engine's own, and record every request."""

from __future__ import annotations

import contextlib
import hashlib
import json
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

from scripts.serving.engine import IMPLS, Generation
from scripts.serving.report import excerpt
from scripts.serving.server import GpuSampler, Server, read_gpu
from scripts.serving.summary import judge, score_facts, summarize
from scripts.serving.targets import TARGETS
from scripts.serving.workloads import CASES, CONTENT_COMMIT, SCENARIOS, Prompt, Tokenizer

SCHEMA_VERSION = 1

_REPO = Path(__file__).resolve().parents[2]
_PORT = 30000
_REQUEST_TIMEOUT_S = 10 * 60
# Longer than the sampling interval, so every request has a reading.
_SETTLE_S = 1.5
# The driver frees a killed process's memory within seconds, and a short probe of the card ends.
_RELEASE_S = 30.0


class Run:
    """The record of one target's run, written to ``result.json`` after every request."""

    def __init__(
        self, name: str, model_root: Path, output_dir: Path, run_id: str, commit: str
    ) -> None:
        self.target = TARGETS[name]
        self.model_path = model_root / self.target.model
        self.output_dir = output_dir
        self._start = time.perf_counter()
        self.result: dict = {
            "schema_version": SCHEMA_VERSION,
            "run": {
                "target": name,
                "run_id": run_id,
                "commit": commit,
                "started_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "duration_s": 0.0,
                "status": "error",
                "stage": "prepare",
                "impl": None,
                "item": None,
                "error": "the run did not finish",
            },
            "target": {
                "engine": self.target.engine.name,
                "engine_version": None,
                "model": self.target.model,
                "model_revision": None,
                "dtype": self.target.dtype,
                "gpu": None,
                "gpu_count": self.target.gpu_count,
            },
            "environment": {},
            "servers": [],
            "scenarios": [],
            "requests": [],
            "cases": [],
            "scores": [],
            "summary": {},
        }

    def prepare(self) -> None:
        """Check the checkpoint and record what will run."""
        if not (self.model_path / "config.json").is_file():
            raise FileNotFoundError(f"no checkpoint {self.target.model} under the model root")
        self.result["environment"] = _environment()
        self.result["target"] |= {
            "engine_version": self.target.engine.version(),
            "model_revision": self._model_revision(),
            "gpu": self.result["environment"].get("gpu"),
        }

    def _model_revision(self) -> str:
        """A hash of the checkpoint's JSON files, its chat template, and each weight shard's size
        and last megabyte: reading all the weights would take longer than serving them."""
        digest = hashlib.sha256()
        for path in sorted(self.model_path.iterdir()):
            if path.suffix in (".json", ".jinja"):
                digest.update(path.name.encode() + path.read_bytes())
            elif path.suffix == ".safetensors":
                size = path.stat().st_size
                with path.open("rb") as f:
                    f.seek(max(0, size - 2**20))
                    digest.update(f"{path.name} {size}".encode() + f.read())
        return digest.hexdigest()[:16]

    def save(self) -> None:
        """Replace ``result.json`` whole, so a killed run leaves the last complete record."""
        self.result["run"]["duration_s"] = round(time.perf_counter() - self._start, 1)
        partial = self.output_dir / "result.json.partial"
        partial.write_text(json.dumps(self.result, ensure_ascii=False) + "\n")
        partial.replace(self.output_dir / "result.json")

    def enter(self, stage: str, impl: str | None = None) -> None:
        self.result["run"] |= {"stage": stage, "impl": impl, "item": None}
        self.save()

    def begin(self, item: str) -> None:
        """Name the request about to be sent, so a run that ends inside it says which it was."""
        self.result["run"]["item"] = item
        self.save()

    def log(self, event: str, *, text: dict[str, str] | None = None, **facts) -> None:
        """One line of ``run.log``, also printed: time, stage, event and ``key=value`` facts,
        with each *text* as an indented block below."""
        now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        run = self.result["run"]
        if run["impl"]:
            facts = {"impl": run["impl"], **facts}
        fields = " ".join(
            f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in facts.items()
        )
        lines = [f"{now} {run['stage']:<11} {event:<8} {fields}".rstrip()]
        for label, block in (text or {}).items():
            lines += [f"    {label:<7} {line}" for line in block.splitlines() or [""]]
        print("\n".join(lines), flush=True)
        with (self.output_dir / "run.log").open("a") as f:
            f.write("\n".join(lines) + "\n")


def _environment() -> dict:
    """What ``collect_env.py`` reads, in a process of its own: it opens a CUDA context."""
    script = _REPO / "scripts" / "ci" / "collect_env.py"
    out = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def _wait_for_memory(run: Run) -> None:
    """Wait until the card has the target's memory free."""
    # Long enough for a short job to leave the card, short enough to leave time for the run.
    deadline = time.perf_counter() + 20 * 60
    while True:
        gpu = read_gpu()
        if gpu and gpu.total_mib - gpu.used_mib >= run.target.min_free_gib * 1024:
            return
        if time.perf_counter() > deadline:
            raise TimeoutError(f"the card never had {run.target.min_free_gib} GiB free")
        time.sleep(10)


def _card_gets_idle(run: Run) -> bool:
    """Whether the card is empty within ``_RELEASE_S``. The log says what it held if not."""
    deadline = time.perf_counter() + _RELEASE_S
    while True:
        gpu = read_gpu()
        # Above what an idle card holds, and below what a process's context adds.
        if gpu and gpu.used_mib <= 64:
            return True
        if time.perf_counter() >= deadline:
            run.log("card_busy", used_mib=gpu and gpu.used_mib)
            return False
        time.sleep(1)


@contextlib.contextmanager
def _serving(run: Run, impl: str, caches: Path) -> Iterator[tuple[Server, GpuSampler, dict]]:
    """The server of *impl*, ready, with its record appended to the result."""
    target, engine = run.target, run.target.engine
    run.enter("wait_gpu", impl)
    _wait_for_memory(run)
    idle = _card_gets_idle(run)
    run.enter("start", impl)
    server = Server(
        engine,
        impl,
        run.model_path,
        _PORT,
        target.server_args,
        caches / impl,
        run.output_dir / f"server-{impl}.log",
    )
    record = {
        "impl": impl,
        "command": [target.model if a == str(run.model_path) else a for a in server.command],
        "gpu_idle": idle,
    }
    run.result["servers"].append(record)
    try:
        with GpuSampler() as gpu:
            ready_s = server.wait_ready()
            log = server.log()
            compiles = engine.compiles(log)
            compiled = len(compiles)
            record |= {
                "ready_s": round(ready_s, 1),
                "startup_compiled_kernels": compiled,
                "startup_compile_s": sum(c.seconds for c in compiles),
                "startup_compiles": [vars(c) for c in compiles],
            }
            record |= vars(engine.startup(log))
            run.log(
                "ready",
                ready_s=ready_s,
                compiled=compiled,
                compile_s=record["startup_compile_s"],
            )
            run.save()
            # With an empty cache, only TileOPs' model compiles TileOPs kernels.
            if (compiled > 0) != (impl == "tileops"):
                raise RuntimeError(f"the server does not run the {impl} model")
            yield server, gpu, record
            readings = gpu.since(0)
            if readings:
                peak = max(r.used_mib for r in readings)
                record["peak_gpu_gib"] = round(peak / 1024, 2)
    finally:
        server.stop()


def _recheck_card(run: Run, impl: str, record: dict) -> None:
    """Void the stopped server's times if the card is still in use: a process that came during
    the start or a first request is in the memory those times take for the server's own."""
    if _card_gets_idle(run):
        return
    record["gpu_idle"] = False
    for r in run.result["requests"]:
        if r["impl"] == impl:
            scenario = SCENARIOS[r["scenario"]]
            r["gpu_shared"] = True
            r |= judge(r, scenario.prompt_tokens, scenario.output_tokens)


def _request_record(generation: Generation) -> dict:
    return {
        "prompt_tokens": generation.prompt_tokens,
        "completion_tokens": len(generation.output_ids),
        "cached_tokens": generation.cached_tokens,
        "finish_reason": generation.finish_reason,
        "ttft_ms": generation.arrivals[0][0],
        "e2e_ms": generation.arrivals[-1][0],
        "arrivals": generation.arrivals,
        "output_ids": generation.output_ids,
        "output_text": generation.output_text,
    }


def _time_scenarios(
    run: Run, impl: str, server: Server, gpu: GpuSampler, gpu_idle: bool, prompts: dict
) -> None:
    """Every scenario's first request and repeats, each with what could invalidate its times."""
    # Two more than the statistics need, so a disturbed repeat does not cost the scenario.
    repeats = 5
    # Below the context of the smallest process, above how much the server's own memory moves.
    growth_mib = 256
    engine = run.target.engine
    run.enter("perf", impl)
    # Another process on the card invalidates every later time of this server.
    shared_card = not gpu_idle
    for id_, prompt in prompts.items():
        scenario = SCENARIOS[id_]
        settled = None
        for index in range(1 + repeats):
            run.begin(f"{id_} request {index}")
            offset, start = server.log_size(), time.perf_counter()
            generation = engine.generate(
                _PORT,
                prompt.ids,
                scenario.output_tokens,
                ignore_eos=True,
                timeout_s=_REQUEST_TIMEOUT_S,
            )
            time.sleep(_SETTLE_S)
            compiles = engine.compiles(server.log(offset))
            readings = gpu.since(start)
            if index == 0:
                settled = readings and readings[-1].used_mib
            shared = None
            if readings and settled:
                grown = max(r.used_mib for r in readings) - settled
                shared_card = shared_card or (index > 0 and grown > growth_mib)
                shared = shared_card
            record = {
                "impl": impl,
                "scenario": id_,
                "index": index,
                "phase": "first" if index == 0 else "repeat",
                **_request_record(generation),
                "compiled_kernels": len(compiles),
                "compiles": [vars(c) for c in compiles],
                "gpu_shared": shared,
                "gpu_used_mib": readings and max(r.used_mib for r in readings),
                "gpu_clock_mhz": readings and statistics.median(r.clock_mhz for r in readings),
            }
            record |= judge(record, scenario.prompt_tokens, scenario.output_tokens)
            run.result["requests"].append(record)
            run.save()
            run.log(
                "request",
                scenario=id_,
                index=index,
                phase=record["phase"],
                **{"in": record["prompt_tokens"], "out": record["completion_tokens"]},
                ttft_ms=record["ttft_ms"],
                tpot_ms=record["tpot_ms"],
                e2e_ms=record["e2e_ms"],
                compiled=record["compiled_kernels"],
                valid=record["valid"],
                reason=record["invalid_reason"],
                text={
                    "INPUT": excerpt(prompt.text, 600),
                    "OUTPUT": excerpt(generation.output_text, 600),
                }
                if index == 0
                else None,
            )


def _answer_cases(run: Run, server: Server, record: dict, prompts: dict) -> None:
    """TileOPs' answer to every correctness case."""
    engine = run.target.engine
    run.enter("correctness", "tileops")
    offset = server.log_size()
    for entry in run.result["cases"]:
        case, prompt = CASES[entry["id"]], prompts[entry["id"]]
        run.begin(case.id)
        generation = engine.generate(
            _PORT,
            prompt.ids,
            case.max_new_tokens,
            ignore_eos=case.ignore_eos,
            timeout_s=_REQUEST_TIMEOUT_S,
        )
        entry |= _request_record(generation) | {
            "expect_found": None if case.expect is None else case.expect in generation.output_text,
        }
        run.save()
        run.log(
            "case",
            id=case.id,
            **{"in": entry["prompt_tokens"], "out": entry["completion_tokens"]},
            finish=entry["finish_reason"],
            expect=repr(case.expect),
            found=entry["expect_found"],
            text={
                "INPUT": excerpt(prompt.text, 600),
                "OUTPUT": excerpt(generation.output_text, 600),
            },
        )
    record["decode_used_graph"] = engine.decode_used_graph(server.log(offset))


def _score_outputs(run: Run, prompts: dict) -> None:
    """The native model's scores of every case's answer and every distinct output of a scenario."""
    engine = run.target.engine
    run.enter("score", "native")
    distinct = {}
    for r in run.result["requests"]:
        if r["impl"] == "tileops":
            distinct.setdefault((r["scenario"], tuple(r["output_ids"])), r)
    subjects = [("case", c["id"], c) for c in run.result["cases"]]
    subjects += [("scenario", r["scenario"], r) for r in distinct.values()]
    for kind, id_, answer in subjects:
        run.begin(id_)
        start = time.perf_counter()
        scores = engine.score(_PORT, prompts[id_].ids, answer["output_ids"], _REQUEST_TIMEOUT_S)
        entry = {
            kind: id_,
            "index": answer.get("index"),
            "e2e_ms": round((time.perf_counter() - start) * 1000, 1),
            "native_logprobs": scores.logprobs,
            "native_top1_ids": scores.top1_ids,
            "native_top1_logprobs": scores.top1_logprobs,
            **score_facts(answer["output_ids"], scores),
        }
        run.result["scores"].append(entry)
        run.save()
        run.log(
            "score",
            **{kind: id_},
            index=entry["index"],
            status=entry["status"],
            not_top1=entry["not_top1"],
            max_gap=entry["max_gap"],
            first_bad_token=entry["first_bad_token"],
        )


def _planned(run: Run) -> dict[str, Prompt]:
    """Every prompt by workload id, and the workloads' entries in the result."""
    tokenizer = Tokenizer(run.model_path, _REPO)
    prompts = {}
    for id_ in run.target.scenarios:
        scenario = SCENARIOS[id_]
        prompt = prompts[id_] = scenario.build(scenario, tokenizer)
        run.result["scenarios"].append(
            {
                "id": id_,
                "version": scenario.version,
                "prompt_tokens": scenario.prompt_tokens,
                "output_tokens": scenario.output_tokens,
                "cached_prefix_tokens": 0,
                "concurrency": 1,
                "length_source": scenario.length_source,
                "content_commit": CONTENT_COMMIT,
                "content_paths": prompt.paths,
                "input_ids": prompt.ids,
                "input_text": prompt.text,
            }
        )
    for id_ in run.target.cases:
        case = CASES[id_]
        prompt = prompts[id_] = case.build(tokenizer)
        run.result["cases"].append(
            {
                "id": id_,
                "version": case.version,
                "kind": case.kind,
                "content_commit": CONTENT_COMMIT if prompt.paths else None,
                "content_paths": prompt.paths,
                "input_ids": prompt.ids,
                "input_text": prompt.text,
                "max_new_tokens": case.max_new_tokens,
                "ignore_eos": case.ignore_eos,
                "expect": case.expect,
            }
        )
    return prompts


def _terminated(*_) -> None:
    # Not an OSError: a card reading would take that for a failed nvidia-smi.
    raise RuntimeError("the run was told to stop")


def run_target(
    name: str, model_root: Path, output_dir: Path, run_id: str, commit: str, history: list[dict]
) -> dict:
    """Run target *name* on its checkpoint under *model_root*, writing ``result.json``, ``run.log``
    and the server logs to *output_dir*. A failure ends the run, not the caller: it is the
    result's ``run.error``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    run = Run(name, model_root, output_dir, run_id, commit)
    run.save()
    # An exception unwinds to the server's stop; the default SIGTERM action would not.
    signal.signal(signal.SIGTERM, _terminated)
    try:
        run.prepare()
        prompts = _planned(run)
        timed = {id_: prompts[id_] for id_ in run.target.scenarios}
        with tempfile.TemporaryDirectory() as caches:
            for impl in IMPLS:
                with _serving(run, impl, Path(caches)) as (server, gpu, record):
                    _time_scenarios(run, impl, server, gpu, record["gpu_idle"], timed)
                    if impl == "tileops":
                        _answer_cases(run, server, record, prompts)
                    else:
                        _score_outputs(run, prompts)
                _recheck_card(run, impl, record)
        run.result["run"]["error"] = None
        run.enter("done")
    except Exception as e:
        run.result["run"]["error"] = f"{type(e).__name__}: {e}"
        run.log("error", text={"ERROR": run.result["run"]["error"]})
    run.result["summary"] = summarize(run.result, history)
    run.result["run"]["status"] = run.result["summary"]["status"]
    run.save()
    summary = run.result["summary"]
    run.log(
        "result",
        status=summary["status"],
        cases=f"{summary['cases_passed']}/{summary['cases_total']}",
        regressions=len(summary["regressions"]),
    )
    return run.result
