"""Evaluate a harness on a split (PLAN.md Section 8.1), and serve ``score_train`` probes (8.2).

For each task: a fresh sandbox, a world session token bound to the task's T, a run token with the
per-task dollar cap (enforced by the proxy), and the wall-time limit. Results go to
runs/<harness>/<split>/<task_id>/: decision.json, transcript.jsonl (written by the proxy), usage.json
(from the ledger), run_meta.json, run.log, score.json. A task with a finished score.json is skipped.

    .venv/bin/python -m outer.evaluate h000 train [--tasks t_..] [--parallel 8]

Needs the world service and the llm proxy running (README.md).
"""

from __future__ import annotations

import argparse
import datetime
import functools
import json
import re
import secrets
import shutil
import threading
import time
import traceback
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from outer.config import Config, load_config, token_secret
from outer.score import CachedLookup, Truth, read_json, score_run, summarize
from services.aliases import alias_state
from services.llm.ledger import read_entries
from services.llm.ledger import summarize as ledger_summary
from services.tokens import run_token, world_token

EVAL_VERSION = "4"  # 2: no distance in score_train results; 3: run profiles; 4: answer scan, probe task-run cap


def task_ids(cfg: Config, split: str, all_kinds: bool = False) -> list[str]:
    """The split's task ids, restricted to the run's task kinds (cfg.kinds) unless all_kinds."""
    tids = list(json.loads((cfg.root / "tasks" / "index.json").read_text())[split])
    if all_kinds or not cfg.kinds:
        return tids
    neg = set(negative_ids(cfg))
    return [t for t in tids if task_kind(cfg, t, neg) in cfg.kinds]


def task_kind(cfg: Config, task_id: str, negatives: set[str] | None = None) -> str:
    """merge / split / no_merge / no_split, from the task file (1 or 2 segments) and the index's list of
    negatives: no truth/ needed (matches truth/ on every task, checked 2026-11-29)."""
    neg = set(negative_ids(cfg)) if negatives is None else negatives
    n = _n_segments(str(task_file(cfg, task_id)))
    return ("no_" if task_id in neg else "") + ("split" if n == 1 else "merge")


@functools.cache
def _n_segments(path: str) -> int:
    return len(json.loads(Path(path).read_text())["neuroglancer"]["layers"][1]["segments"])


def negative_ids(cfg: Config) -> list[str]:
    """Task ids (all splits) of the negative tasks: no edit needed. Known to the outer harness only."""
    return list(json.loads((cfg.root / "tasks" / "index.json").read_text()).get("negative", []))


def task_file(cfg: Config, task_id: str) -> Path:
    return cfg.root / "tasks" / f"{task_id}.json"


# ============================================================================ per-task answer scan
#
# The split-only run's first meta session (2026-11-29) put a "probe mode" in its harness that returned
# chosen points per task_id, then used score_train's hit/miss as an oracle to locate all 50 train cuts
# for $0. A harness that knows which task it is on can carry per-task answers; nothing that solves the
# task from the data needs to. So score_train refuses, and the outer harness rejects, any harness that
# reads the task id or contains an identifier of a train task: its id, its time T, or its segment ids
# as the meta-agent sees them (user, 2026-11-29).

TASK_ID_READ = re.compile(r"""["']task_id["']""")
NOTES_READ = re.compile(r"""NOTES\.md["']""")  # NOTES.md may name train tasks (it documents them); code may not read it


def task_identifiers(cfg: Config) -> dict[str, str]:
    """identifier string -> train task id, for every train task (all kinds) the meta-agent can see."""
    from services.aliases import alias_state

    secret = token_secret(cfg)
    out: dict[str, str] = {}
    for t in task_ids(cfg, "train", all_kinds=True):
        st = alias_state(json.loads(task_file(cfg, t).read_text()), secret)
        out[t] = t
        ts = st["timestamp_utc"]
        out[ts[:19]] = t  # to the second, both separators
        out[ts[:19].replace("T", " ")] = t
        out[str(int(datetime.datetime.fromisoformat(ts).timestamp()))] = t
        for seg in st["neuroglancer"]["layers"][1]["segments"]:
            out[str(seg)] = t
    return out


def scan_answers(harness_dir: Path, identifiers: dict[str, str], limit: int = 20) -> list[dict[str, Any]]:
    """Places in a harness folder that read the task id or name a specific train task. Every file is
    searched (text and binary) except the top-level NOTES.md, which may discuss train tasks; a .py line that
    reads "task_id" or NOTES.md counts unless it is a comment."""
    hits: list[dict[str, Any]] = []
    pat = re.compile("|".join(re.escape(k) for k in sorted(identifiers, key=len, reverse=True)).encode()) \
        if identifiers else None
    for p in sorted(Path(harness_dir).rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts or p.suffix == ".pyc":
            continue
        rel = str(p.relative_to(harness_dir))
        data = p.read_bytes()
        if p.suffix == ".py":
            for i, line in enumerate(data.decode(errors="replace").splitlines(), 1):
                if line.lstrip().startswith("#"):
                    continue
                for rx, what in ((TASK_ID_READ, "reads the task id"), (NOTES_READ, "reads NOTES.md")):
                    if rx.search(line):
                        hits.append({"file": rel, "line": i, "what": what, "text": line.strip()[:160]})
        if pat is not None and rel != "NOTES.md":
            m = pat.search(data)
            if m:
                hits.append({"file": rel, "line": data[:m.start()].count(b"\n") + 1,
                             "what": f"names train task {identifiers[m.group().decode()]}", "text": m.group().decode()})
        if len(hits) >= limit:
            break
    return hits


def describe_answer_hits(hits: list[dict[str, Any]]) -> str:
    return "; ".join(f"{h['file']}:{h['line']} {h['what']}" for h in hits[:5]) + (" ..." if len(hits) > 5 else "")


class ServicesDown(BaseException):
    """The world service or the proxy stopped. Runs from then on would fail through no fault of the
    harness, so nothing more is recorded (a BaseException: no `except Exception` turns it into a score)."""


def services_down(cfg: Config, runner: Any = None) -> list[str]:
    """The services that do not answer: the runner's sockets if it has them, else config.yaml's."""
    import socket

    if runner is not None and hasattr(runner, "world_socket"):
        socks = [("world", runner.world_socket), ("llm proxy", runner.llm_socket)]
    else:
        socks = [("world", cfg.path("world.socket")), ("llm proxy", cfg.path("proxy.socket"))]
    down = []
    for name, path in socks:
        s = socket.socket(socket.AF_UNIX)
        try:
            s.connect(str(path))
        except OSError:
            down.append(f"{name} ({path})")
        finally:
            s.close()
    return down


def check_services(cfg: Config, runner: Any = None) -> None:
    down = services_down(cfg, runner)
    if down:
        raise SystemExit(f"not running: {', '.join(down)}. Start the services (README.md), then rerun.")


class Evaluator:
    def __init__(self, cfg: Config, runner: Any, lookup: Any, truth: Callable[[str], dict[str, Any]] | None = None):
        self.cfg, self.runner, self.lookup = cfg, runner, lookup
        self.truth = truth or Truth(cfg.root / "truth")
        self.secret = token_secret(cfg)
        self.ledger_path = cfg.root / "ledger.jsonl"
        self.log_root = cfg.root  # the proxy writes transcripts relative to its own root (the repo)
        self.radius_nm = float(cfg["scoring"]["hit_radius_um"]) * 1000.0
        self._score_lock = threading.Lock()

    def run_task(self, harness_dir: Path, task_id: str, run_dir: Path, owner_prefix: str,
                 group: str | None = None, group_cap_usd: float | None = None) -> dict[str, Any]:
        run_dir = Path(run_dir)
        done = read_json(run_dir / "score.json")
        if done is not None:
            return done
        if run_dir.exists():
            shutil.rmtree(run_dir)
        workdir, outdir = run_dir / "workdir", run_dir / "out"
        for d in (workdir, outdir, workdir / ".home", workdir / ".tmp"):
            d.mkdir(parents=True, exist_ok=True)
        state = json.loads(task_file(self.cfg, task_id).read_text())
        tpath = run_dir / "task.json"  # what the harness sees: segment ids as this task's aliases
        tpath.write_text(json.dumps(alias_state(state, self.secret), indent=1) + "\n")
        attempt = secrets.token_hex(4)
        owner = f"{owner_prefix}/{task_id}/{attempt}"
        wall_s = float(self.cfg["limits"]["task_wall_s"])
        cap = float(self.cfg["budget_usd"]["per_task"])
        models = list(self.cfg["models"]["inner_allowed"])
        conf = {
            "world_token": world_token(self.secret, task_id, state["timestamp_utc"]),
            "llm_token": run_token(self.secret, owner, cap, models, str(run_dir.resolve().relative_to(self.log_root.resolve())),
                                   group=group, group_cap_usd=group_cap_usd),
            "limits": {"wall_s": wall_s, "deadline_unix": time.time() + wall_s, "usd_cap": cap, "models": models},
        }
        (outdir / "config.json").write_text(json.dumps(conf))
        meta = self.runner.run_harness(Path(harness_dir).resolve(), tpath.resolve(), workdir, outdir,
                                       wall_s + 30.0, run_dir / "run.log")
        down = services_down(self.cfg, self.runner)
        if down:  # the run may have failed because of it: record nothing, stop everything
            from outer.sandbox import stop_all_containers

            stop_all_containers()
            raise ServicesDown(f"{', '.join(down)} stopped during evaluation; nothing recorded for {task_id}. "
                               "Restart the services, then rerun the same command to resume.")
        meta.update(owner=owner, task_id=task_id, eval_version=EVAL_VERSION)
        if (outdir / "decision.json").exists():
            shutil.copy(outdir / "decision.json", run_dir / "decision.json")
        err = read_json(outdir / "error.json")
        if err is not None:
            meta["error"] = {k: err.get(k) for k in ("type", "message")}
            shutil.copy(outdir / "error.json", run_dir / "error.json")
        (outdir / "config.json").unlink(missing_ok=True)
        (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
        usage = ledger_summary(self.ledger_path, owner_prefix=owner)
        usage["refused_budget"] = sum(1 for e in read_entries(self.ledger_path)
                                      if e.get("owner") == owner and e.get("status") == "refused_budget")
        usage["owner"] = owner
        (run_dir / "usage.json").write_text(json.dumps(usage, indent=1) + "\n")
        with self._score_lock:  # the lookup cache is shared
            return score_run(run_dir, task_id, self.truth(task_id), self.lookup, self.radius_nm)

    def evaluate(self, harness: str, split: str, tids: list[str] | None = None, parallel: int | None = None,
                 harness_dir: Path | None = None, run_root: Path | None = None,
                 progress: bool = True) -> dict[str, Any]:
        check_services(self.cfg, self.runner)
        tids = list(tids) if tids else task_ids(self.cfg, split)
        harness_dir = Path(harness_dir or self.cfg.harnesses_dir / harness)
        run_root = Path(run_root or self.cfg.runs_dir / harness / split)
        parallel = int(parallel or self.cfg["limits"]["parallel_tasks"])
        scores: dict[str, dict[str, Any]] = {}

        def one(t: str) -> None:
            try:
                s = self.run_task(harness_dir, t, run_root / t, f"{self.cfg.owner_prefix}run/{harness}/{split}")
            except Exception as e:  # noqa: BLE001  (an outer-harness failure, not the harness's)
                traceback.print_exc()
                s = {"task_id": t, "hit": False, "miss_reason": f"evaluator_error: {type(e).__name__}: {e}",
                     "kind": "?", "operation_type": "?", "distance_nm": None, "usd": 0.0}
            scores[t] = s
            if progress:
                print(f"  {harness}/{split}/{t}: {'HIT ' if s['hit'] else 'miss'} "
                      f"{s.get('miss_reason') or ''} d={_fmt(s.get('distance_nm'))} ${s.get('usd', 0):.3f} "
                      f"[{len(scores)}/{len(tids)}]", flush=True)

        with ThreadPoolExecutor(max_workers=max(1, parallel)) as ex:
            list(ex.map(one, tids))
        ordered = [scores[t] for t in tids]
        summary = {"eval_version": EVAL_VERSION, "harness": harness, "split": split, "task_ids": tids,
                   **summarize(ordered)}
        if run_root.exists():
            (run_root / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        return summary


def _fmt(d: Any) -> str:
    return "-" if d is None else f"{d / 1000:.2f}um"


def load_scores(cfg: Config, harness: str, split: str) -> dict[str, dict[str, Any]]:
    out = {}
    for t in task_ids(cfg, split):
        s = read_json(cfg.runs_dir / harness / split / t / "score.json")
        if s is not None:
            out[t] = s
    return out


# ============================================================================ score_train probes


SCORE_TRAIN = r'''#!/usr/bin/env python3
"""score_train: run the harness in /work/harness on train tasks and print hit/miss, miss reason, cost.

    score_train t_0123abcd t_4567ef01 ...     run these train tasks (each in a fresh sandbox)
    score_train --all-examples                run the example tasks listed in /work/tasks/EXAMPLES
    score_train --wait REQUEST_ID             keep waiting for an earlier request

The harness folder is snapshotted when you call this. Spending comes from the session's probe
budget. Per-task details (decision.json, transcript.jsonl, run.log, error.json) are copied to
/probe/results/<request>/<task_id>/.
"""
import json, os, shutil, sys, time, uuid
PROBE = "/probe"
def wait(rid, timeout):
    res = os.path.join(PROBE, "results", rid, "result.json")
    t0 = time.time()
    while time.time() - t0 < timeout:
        if os.path.exists(res):
            r = json.load(open(res))
            if r.get("error"):
                print("ERROR:", r["error"]); return 1
            print(f"request {rid}: {r['summary']}")
            print(f"{'task':12} {'type':8} {'result':5} {'miss_reason':24} {'usd':>7} {'wall_s':>7}")
            for t in r["tasks"]:
                print(f"{t['task_id']:12} {t.get('kind') or t.get('operation_type','?'):8} {'HIT' if t['hit'] else 'miss':5} "
                      f"{(t.get('miss_reason') or ''):24} {t.get('usd',0):7.3f} {(t.get('wall_s') or 0):7.0f}")
            print(f"details: {os.path.join(PROBE, 'results', rid)}/<task_id>/")
            print(f"probe budget left: ${r.get('probe_budget_left_usd', float('nan')):.2f}"
                  + (f"; task runs left: {r['probe_task_runs_left']}" if r.get("probe_task_runs_left") is not None else ""))
            return 0
        time.sleep(3)
    print(f"still running; run: score_train --wait {rid}")
    return 2
def main(a):
    timeout = float(os.environ.get("SCORE_TRAIN_TIMEOUT_S", "1500"))
    if a[:1] == ["--wait"]:
        return wait(a[1], timeout)
    if a[:1] == ["--all-examples"]:
        a = open("/work/tasks/EXAMPLES").read().split()
    if not a:
        print(__doc__); return 2
    rid = time.strftime("%H%M%S") + "_" + uuid.uuid4().hex[:6]
    d = os.path.join(PROBE, "requests", rid)
    shutil.copytree("/work/harness", os.path.join(d, "harness"),
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    json.dump({"task_ids": a}, open(os.path.join(d, "request.json"), "w"))
    open(os.path.join(d, "READY"), "w").close()
    print(f"submitted request {rid} for {len(a)} task(s)", flush=True)
    return wait(rid, timeout)
sys.exit(main(sys.argv[1:]))
'''


# what a score_train probe reports per task: no distance to the true location (a few probes at known
# points would trilaterate it exactly) and no raw root ids
PROBE_FIELDS = ("task_id", "kind", "operation_type", "action", "hit", "miss_reason", "usd", "wall_s", "tokens",
                "requests")


class ProbeServer:
    """Watches <probe_dir>/requests/ for score_train requests from a meta-agent session and evaluates
    each snapshot on the requested train tasks (fresh sandboxes, the session's probe budget)."""

    def __init__(self, ev: Evaluator, probe_dir: Path, session: str, allowed_tasks: list[str],
                 probe_budget_usd: float, run_root: Path, max_task_runs: int | None = None,
                 identifiers: dict[str, str] | None = None):
        self.ev, self.probe_dir, self.session = ev, Path(probe_dir), session
        self.allowed = set(allowed_tasks)
        self.budget = float(probe_budget_usd)
        self.prefix = f"{ev.cfg.owner_prefix}probe/{session}"
        self.group = self.prefix
        self.run_root = Path(run_root)
        self.max_task_runs = None if max_task_runs is None else int(max_task_runs)
        self.task_runs = 0  # accepted so far (a refused request costs none)
        self.identifiers = identifiers  # None: no answer scan (tests that probe an oracle harness)
        self._count_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        (self.probe_dir / "requests").mkdir(parents=True, exist_ok=True)
        (self.probe_dir / "results").mkdir(parents=True, exist_ok=True)

    def start(self) -> ProbeServer:
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)

    def spent(self) -> float:
        return ledger_summary(self.ev.ledger_path, owner_prefix=f"{self.prefix}/")["usd"]

    def _loop(self) -> None:
        busy: set[str] = set()
        while not self._stop.is_set():
            for ready in sorted((self.probe_dir / "requests").glob("*/READY")):
                rid = ready.parent.name
                if rid in busy or (ready.parent / "CLAIMED").exists():
                    continue
                (ready.parent / "CLAIMED").touch()
                busy.add(rid)
                threading.Thread(target=self._handle, args=(rid,), daemon=True).start()
            self._stop.wait(2.0)

    def _handle(self, rid: str) -> None:
        req_dir = self.probe_dir / "requests" / rid
        out_dir = self.probe_dir / "results" / rid
        out_dir.mkdir(parents=True, exist_ok=True)
        result: dict[str, Any] = {"request_id": rid}
        try:
            req = json.loads((req_dir / "request.json").read_text())
            tids = [str(t) for t in req.get("task_ids", [])]
            bad = [t for t in tids if t not in self.allowed]
            if bad:
                raise ValueError(f"not train task ids: {bad[:5]} (score_train runs train tasks only)")
            if self.spent() >= self.budget:
                raise ValueError(f"probe budget of ${self.budget:.2f} is used up")
            harness_dir = req_dir / "harness"
            if not (harness_dir / "harness.py").exists():
                raise ValueError("no harness.py in /work/harness")
            hits = scan_answers(harness_dir, self.identifiers) if self.identifiers is not None else []
            if hits:
                raise ValueError("refused: the harness reads the task id or names specific train tasks ("
                                 + describe_answer_hits(hits) + "). score_train runs only harnesses that solve "
                                 "each task from its data; keep per-task notes outside /work/harness (TASK.md)")
            with self._count_lock:
                if self.max_task_runs is not None and self.task_runs + len(tids) > self.max_task_runs:
                    raise ValueError(f"probe task-run cap: {self.task_runs} of {self.max_task_runs} task runs used "
                                     f"this session; {len(tids)} requested")
                self.task_runs += len(tids)
            scores = []
            par = int(self.ev.cfg["limits"]["parallel_tasks"])

            def one(t: str) -> dict[str, Any]:
                rd = self.run_root / rid / t
                s = self.ev.run_task(harness_dir, t, rd, f"{self.prefix}/{rid}", group=self.group,
                                     group_cap_usd=self.budget)
                dst = out_dir / t
                dst.mkdir(parents=True, exist_ok=True)
                for name in ("decision.json", "transcript.jsonl", "run.log", "error.json", "usage.json"):
                    if (rd / name).exists():
                        shutil.copy(rd / name, dst / name)
                if (rd / "media").exists():
                    shutil.copytree(rd / "media", dst / "media", dirs_exist_ok=True)
                return {k: s.get(k) for k in PROBE_FIELDS}

            with ThreadPoolExecutor(max_workers=max(1, par)) as ex:
                scores = list(ex.map(one, tids))
            n, k = len(scores), sum(bool(s["hit"]) for s in scores)
            result.update(tasks=scores, summary=f"{k}/{n} hits, ${sum(s['usd'] or 0 for s in scores):.3f}")
        except Exception as e:  # noqa: BLE001
            result["error"] = f"{type(e).__name__}: {e}"
        result["probe_budget_left_usd"] = max(0.0, self.budget - self.spent())
        if self.max_task_runs is not None:
            result["probe_task_runs_left"] = self.max_task_runs - self.task_runs
        tmp = out_dir / "result.json.tmp"
        tmp.write_text(json.dumps(result, indent=1))
        tmp.rename(out_dir / "result.json")


def main(argv: list[str] | None = None) -> None:
    from outer.sandbox import make_runner
    from services.world.server import FlyWireBackend

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("harness")
    ap.add_argument("split", choices=["train", "val", "test"])
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--parallel", type=int, default=None)
    ap.add_argument("--yes", action="store_true", help="confirm running the test split")
    args = ap.parse_args(argv)
    cfg = load_config()
    from outer.sandbox import install_stop_handlers
    install_stop_handlers()  # Ctrl-C / kill also stops the containers
    if args.split == "test" and not args.yes:
        raise SystemExit("the test split runs once, at the end, after asking the user (PLAN.md 8.4); pass --yes")
    backend = FlyWireBackend(cfg["flywire"]["datastack"], cfg["flywire"]["em_source"], cfg.path("world.cache_dir"))
    ev = Evaluator(cfg, make_runner(cfg), CachedLookup(backend))
    s = ev.evaluate(args.harness, args.split, args.tasks, args.parallel)
    a = s["all"]
    print(f"{args.harness} {args.split}: {a['hits']}/{a['n']} hits, ${s['usd_total']:.2f}; misses {s['miss_reasons']}")


if __name__ == "__main__":
    main()
