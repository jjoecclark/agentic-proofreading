"""Phases 5-6 dry run with no API spend: the real Claude Agent SDK + Claude Code CLI run in the sandbox
against a scripted fake upstream that writes a harness, calls score_train, and stops. Then the loop
evaluates it, builds feedback, runs a revise round, and applies the keep rule."""

from __future__ import annotations

import json

import pytest

from outer.evaluate import Evaluator
from outer.sandbox import ApptainerRunner
from outer.score import CachedLookup
from tests.conftest import APPTAINER_IMAGE, HARNESS_DIR, close_env, make_env, needs_apptainer

TRIVIAL = (HARNESS_DIR / "trivial" / "harness.py").read_text()


def tool_names(body):
    return {t.get("name") for t in body.get("tools") or []}


def n_tool_results(body):
    return sum(1 for m in body["messages"] if m["role"] == "user" and isinstance(m["content"], list)
               for b in m["content"] if isinstance(b, dict) and b.get("type") == "tool_result")


def scripted_meta(body):
    """Claude Code main-loop requests carry the Write/Bash tools; everything else gets plain text."""
    if not {"Write", "Bash"} <= tool_names(body):
        return "ok"
    k = n_tool_results(body)
    revising = "round 1" in json.dumps(body["messages"][0])
    if revising:  # round 1: read the feedback README, then stop without changes
        if k == 0:
            return {"content": [{"type": "tool_use", "id": "toolu_r1", "name": "Bash",
                                 "input": {"command": "cat /work/feedback/README.md; ls /work/feedback/train | head",
                                           "description": "read feedback"}}], "stop_reason": "tool_use"}
        return "No change this round."
    steps = [
        ("Write", {"file_path": "/work/harness/harness.py", "content": TRIVIAL}),
        ("Write", {"file_path": "/work/harness/NOTES.md", "content": "# h000\nnearest L2 pair / L2 centroid.\n"}),
        ("Bash", {"command": "score_train --all-examples", "timeout": 600000, "description": "probe"}),
    ]
    if k < len(steps):
        name, inp = steps[k]
        return {"content": [{"type": "text", "text": f"step {k}"},
                            {"type": "tool_use", "id": f"toolu_{k:02d}", "name": name, "input": inp}],
                "stop_reason": "tool_use"}
    return "Built h000."


@pytest.fixture
def meta_env():
    env, servers = make_env(n_strips=4, reply=scripted_meta)
    env.cfg["limits"]["meta_wall_s"] = 900
    env.cfg["budget_usd"]["total"] = 1000.0
    env.cfg["loop"].update(max_rounds=2, accept_min_gain_pp=1.0, plateau_rounds=3)
    yield env
    close_env(env, servers)


def test_loop_adopts_h000_from_outer_create():
    """After `outer.create` wrote h000, the loop evaluates it as round 0 instead of starting round 0 again."""
    from outer.loop import load_state, round_estimate, run_rounds
    from outer.sandbox import LocalRunner
    from tests.conftest import harness_copy

    env, servers = make_env(n_strips=4)
    try:
        env.cfg["budget_usd"]["total"] = 10.0  # far below a fresh round's worst case ($50 + 4 tasks x $2)
        env.cfg["loop"].update(max_rounds=1)
        harness_copy("trivial", env.root).rename(env.root / "harnesses/h000")
        sdir = env.root / "runs/meta/round_000"
        (sdir / "probe/results/170000_aaaaaa").mkdir(parents=True)
        (sdir / "probe/results/170000_aaaaaa/result.json").write_text(json.dumps({"tasks": [{"usd": 0.01}] * 4}))
        (sdir / "session.json").write_text(json.dumps({"session": "round_000", "round": 0, "harness": "h000", "ok": True,
                                                       "meta_usd": 2.5, "probe_usd": 0.04, "meta_requests": 9,
                                                       "probe_requests": 4, "wall_s": 600.0, "scan": [],
                                                       "has_notes": True}))
        assert round_estimate(env.cfg, {"rounds": []}, {"session": "round_000"}) == pytest.approx(4 * 0.015)
        ev = Evaluator(env.cfg, LocalRunner(env.world_socket, env.llm_socket), CachedLookup(env.backend), truth=env.truth)
        st = run_rounds(env.cfg, yes=True, allow_scan_hits=False, ev=ev)
        r0 = st["rounds"][0]
        assert r0["harness"] == "h000" and r0["session"] == "round_000" and r0["meta_usd"] == 2.5
        assert r0["evaluated"] and r0["kept"] and load_state(env.cfg)["best"] == "h000"
        assert not (env.root / "runs/meta/round_000_a1").exists()
        assert not any(json.loads(x)["owner"].startswith("meta/") for x in (env.root / "ledger.jsonl").read_text().splitlines())
    finally:
        close_env(env, servers)


def test_loop_records_test_every_round_but_never_uses_or_shows_it():
    """Each evaluated harness also runs on test; decide() uses val only and the feedback has no test."""
    from outer.feedback import build_feedback
    from outer.loop import decide, run_rounds
    from outer.sandbox import LocalRunner
    from tests.conftest import harness_copy

    env, servers = make_env(n_strips=6, test_strips=2, negatives=True)
    try:
        env.cfg["budget_usd"]["total"] = 1000.0
        env.cfg["loop"].update(max_rounds=1, evaluate_test_every_round=True)
        harness_copy("trivial", env.root).rename(env.root / "harnesses/h000")
        (env.root / "runs/meta/round_000").mkdir(parents=True)
        (env.root / "runs/meta/round_000/session.json").write_text(json.dumps(
            {"session": "round_000", "round": 0, "harness": "h000", "ok": True, "meta_usd": 0.0, "probe_usd": 0.0,
             "meta_requests": 0, "probe_requests": 0, "wall_s": 1.0, "scan": [], "has_notes": True}))
        ev = Evaluator(env.cfg, LocalRunner(env.world_socket, env.llm_socket), CachedLookup(env.backend), truth=env.truth)
        st = run_rounds(env.cfg, yes=True, allow_scan_hits=False, ev=ev)
        r0 = st["rounds"][0]
        idx = json.loads((env.root / "tasks/index.json").read_text())
        assert r0["test"]["all"]["n"] == len(idx["test"]) == 4 and r0["test"]["score"] is not None
        assert r0["val"]["score"] == pytest.approx(0.0)  # trivial: off-target edits, never none
        assert all((env.root / "runs/h000/test" / t / "score.json").exists() for t in idx["test"])
        # a second harness that differs from h000 only on test is not kept: decide() reads val only
        harness_copy("trivial", env.root).rename(env.root / "harnesses/h001")
        import shutil
        shutil.copytree(env.root / "runs/h000/val", env.root / "runs/h001/val")
        assert decide(env.cfg, st, "h001")[0] is False
        fb = build_feedback(env.cfg, 1, "h000", st, None)
        text = "".join(p.read_text(errors="replace") for p in fb.rglob("*") if p.is_file())
        assert not any(t in text for t in idx["test"] + idx["val"])
        assert all("test" not in r for r in json.loads((fb / "history.json").read_text())["rounds"])
        # no distance to the true location (trilateration) and no raw root ids reach the meta-agent
        for f in fb.rglob("*"):
            if f.is_file():
                t = f.read_text(errors="replace")
                assert "distance_nm" not in t and "point_roots_at_t" not in t, (f, t[:2000])
        assert all(json.loads(p.read_text()).get("hit") is not None for p in fb.glob("train/*/score.json"))
        from outer.evaluate import PROBE_FIELDS
        assert not any("distance" in f or "root" in f for f in PROBE_FIELDS)
        assert "test" in (env.root / "runs/report.md").read_text()
        assert "true_location_nm_xyz" not in text  # the monitor's field never reaches the meta-agent
        # the monitor export: every evaluated task once, with its true location and the round's decision
        from outer.dashboard_export import export
        m = export(env.cfg)
        res = json.loads((env.root / "runs/dashboard/results.json").read_text())
        rounds = json.loads((env.root / "runs/dashboard/rounds.json").read_text())
        assert m["files"]["results"]["rows"] == len(res)
        assert len([r for r in res if r["harness"] == "h000"]) == sum(len(idx[k]) for k in ("train", "val", "test"))
        assert len([r for r in res if r["harness"] == "h001"]) == len(idx["val"])  # copied in above
        assert all(r["x_nm"] is not None and r["kind"] for r in res)
        assert rounds[0]["harness"] == "h000" and rounds[0]["kept"] == "kept"
        assert any(r["harness"] == "h001" and r["kept"] == "evaluating" for r in rounds)  # runs/h001 exists, not recorded
    finally:
        close_env(env, servers)


@needs_apptainer
def test_meta_session_and_two_rounds(meta_env):
    from outer.loop import load_state, run_rounds

    env = meta_env
    runner = ApptainerRunner(APPTAINER_IMAGE, env.world_socket, env.llm_socket)
    ev = Evaluator(env.cfg, runner, CachedLookup(env.backend), truth=env.truth)
    st = run_rounds(env.cfg, yes=True, allow_scan_hits=False, ev=ev, session_kw={"runner": runner})
    r0 = st["rounds"][0]
    s0 = json.loads((env.root / "runs/meta/round_000/session.json").read_text())
    log = (env.root / "runs/meta/round_000/run.log").read_text()
    assert s0["ok"], (s0, log[-3000:])
    assert (env.root / "harnesses/h000/harness.py").read_text() == TRIVIAL
    assert (env.root / "harnesses/h000/NOTES.md").exists()
    # the meta-agent's requests went through the proxy under its own owner, with the allowed model only
    led = [json.loads(x) for x in (env.root / "ledger.jsonl").read_text().splitlines()]
    meta = [e for e in led if e["owner"] == "meta/round_000"]
    assert meta and all(e["model"] == "claude-opus-5-5" and e["status"] == 200 for e in meta), meta[-3:]
    assert s0["meta_usd"] > 0
    # score_train ran probes on train tasks, paid from the probe budget
    probes = [e for e in led if e["owner"].startswith("probe/round_000/")]
    assert probes and s0["probe_usd"] > 0
    res = list((env.root / "runs/meta/round_000/probe/results").glob("*/result.json"))
    assert res and "hits" in json.loads(res[0].read_text())["summary"]
    # the transcript of the meta session exists and the tool calls are in it
    tr = (env.root / "runs/meta/round_000/transcript.jsonl").read_text()
    assert "score_train" in tr
    # round 0 evaluated on train + val and kept; round 1 (no change) rejected under accept_min_gain_pp=1
    assert r0["kept"] and r0["evaluated"] and r0["train"]["all"]["n"] == 2 and r0["val"]["all"]["n"] == 2
    r1 = st["rounds"][1]
    assert r1["harness"] == "h001" and r1["evaluated"] and not r1["kept"], r1
    assert load_state(env.cfg)["best"] == "h000"
    fb = env.root / "feedback/round_001"
    assert (fb / "README.md").exists() and (fb / "train").exists()
    # the feedback packet never mentions val tasks
    val = json.loads((env.root / "tasks/index.json").read_text())["val"]
    text = "".join(p.read_text(errors="replace") for p in fb.rglob("*") if p.is_file())
    assert not any(t in text for t in val)
    # the revise session saw the feedback (it ran `cat /work/feedback/README.md`)
    tr1 = (env.root / "runs/meta/round_001/transcript.jsonl").read_text()
    assert "Feedback for round 1" in tr1
    assert (env.root / "runs/report.md").exists()


def test_revision_workdir_holds_every_past_harness():
    """A revision session starts from the best harness but sees every earlier one in /work/past_harnesses."""
    from outer.create import prepare_workdir
    from tests.conftest import harness_copy

    env, servers = make_env(n_strips=4)
    try:
        for name in ("h000", "h001", "h002"):
            harness_copy("trivial", env.root).rename(env.root / "harnesses" / name)
            (env.root / "harnesses" / name / "NOTES.md").write_text(f"notes of {name}\n")
        work = env.root / "work_rev"
        prepare_workdir(env.cfg, work, env.root / "harnesses" / "h001", None)
        assert (work / "harness" / "NOTES.md").read_text() == "notes of h001\n"
        assert sorted(p.name for p in (work / "past_harnesses").iterdir()) == ["h000", "h001", "h002"]
        assert (work / "past_harnesses" / "h002" / "NOTES.md").read_text() == "notes of h002\n"
        first = env.root / "work_first"  # round 0 has nothing to start from
        prepare_workdir(env.cfg, first, None, None)
        assert not (first / "past_harnesses").exists()
    finally:
        close_env(env, servers)


def test_split_only_run_profile():
    """OUTER_RUN=split_only: only split tasks, its own folders and ledger owners, its own budget count,
    and the main run's state untouched (user, 2026-11-29)."""
    from outer.config import load_config
    from outer.create import create_prompt, render_task_md
    from outer.evaluate import task_ids, task_kind
    from outer.feedback import build_feedback
    from outer.loop import ledger_total, load_state, run_rounds
    from outer.sandbox import LocalRunner
    from outer.score import kind_of
    from tests.conftest import harness_copy

    env, servers = make_env(n_strips=6, test_strips=2, negatives=True)
    try:
        cfg = load_config(env.root / "config.yaml", check_data=False, run="split_only")
        assert cfg.run_name == "split_only" and cfg.kinds == ["split"] and cfg.owner_prefix == "split_only/"
        assert cfg.runs_dir == env.root / "runs_split" and cfg.harnesses_dir == env.root / "harnesses_split"
        with pytest.raises(SystemExit):
            load_config(env.root / "config.yaml", check_data=False, run="nope")
        cfg["limits"].update(task_wall_s=60, parallel_tasks=4)
        cfg["loop"].update(max_rounds=1, evaluate_test_every_round=True)
        idx = json.loads((env.root / "tasks/index.json").read_text())
        for split in ("train", "val", "test"):  # the kind from task files + index matches truth/
            assert all(task_kind(cfg, t) == kind_of(env.truth(t)) for t in idx[split])
            assert task_ids(cfg, split) == [t for t in idx[split] if kind_of(env.truth(t)) == "split"]
        assert task_ids(cfg, "train") and task_ids(cfg, "val")
        text = render_task_md(cfg) + create_prompt(cfg)
        assert "every task is a split task" in text and "{n_train}" not in text and "{per_task_usd" not in text

        main_ledger_line = {"owner": "meta/round_000", "usd": 7.0}
        with open(env.root / "ledger.jsonl", "a") as f:  # the main run's spend does not count here
            f.write(json.dumps(main_ledger_line) + "\n")
        assert ledger_total(cfg) == 0.0

        cfg.harnesses_dir.mkdir()
        harness_copy("trivial", env.root).rename(cfg.harnesses_dir / "h000")
        (cfg.runs_dir / "meta/round_000").mkdir(parents=True)
        (cfg.runs_dir / "meta/round_000/session.json").write_text(json.dumps(
            {"session": "round_000", "round": 0, "harness": "h000", "ok": True, "meta_usd": 0.0, "probe_usd": 0.0,
             "meta_requests": 0, "probe_requests": 0, "wall_s": 1.0, "scan": [], "has_notes": True}))
        ev = Evaluator(cfg, LocalRunner(env.world_socket, env.llm_socket), CachedLookup(env.backend), truth=env.truth)
        st = run_rounds(cfg, yes=True, allow_scan_hits=False, ev=ev)
        r0 = st["rounds"][0]
        assert st["run"] == "split_only" and r0["kept"]
        for split in ("train", "val", "test"):
            assert r0[split]["all"]["n"] == len(task_ids(cfg, split)) == r0[split]["split"]["n"]
            assert sorted(p.name for p in (cfg.runs_dir / "h000" / split).iterdir() if p.is_dir()) == \
                sorted(task_ids(cfg, split))
        assert not (env.root / "runs/h000").exists() and not (env.root / "runs/loop_state.json").exists()
        owners = [json.loads(x)["owner"] for x in (env.root / "ledger.jsonl").read_text().splitlines()]
        assert all(o.startswith("split_only/") for o in owners if o != "meta/round_000")
        assert ledger_total(cfg) == pytest.approx(sum(r0[k]["usd_total"] or 0 for k in ("train", "val", "test")))
        assert load_state(load_config(env.root / "config.yaml", check_data=False, run="main"))["rounds"] == []

        fb = build_feedback(cfg, 1, "h000", st, None)
        assert fb.parent == cfg.feedback_dir
        assert sorted(p.name for p in (fb / "train").iterdir()) == sorted(task_ids(cfg, "train"))
        assert "(split)" in (fb / "README.md").read_text()
        assert (cfg.runs_dir / "report.md").exists()
    finally:
        close_env(env, servers)


def _probe(srv_dir, harness_src, tids, timeout=120):
    """Submit a score_train request to a ProbeServer watching srv_dir; return its result.json."""
    import shutil
    import time
    import uuid

    rid = uuid.uuid4().hex[:8]
    d = srv_dir / "requests" / rid
    shutil.copytree(harness_src, d / "harness")
    (d / "request.json").write_text(json.dumps({"task_ids": tids}))
    (d / "READY").touch()
    res = srv_dir / "results" / rid / "result.json"
    t0 = time.time()
    while not res.exists() and time.time() - t0 < timeout:
        time.sleep(0.2)
    return json.loads(res.read_text())


def test_answer_scan_and_probe_cap():
    """After the split-only run's first session located every train cut with ~860 free probes (2026-11-29):
    score_train refuses a harness that reads the task id or names a train task, and caps task runs."""
    import shutil

    from outer.evaluate import ProbeServer, scan_answers, task_identifiers, task_ids
    from outer.sandbox import LocalRunner
    from services.aliases import alias_state
    from tests.conftest import harness_copy

    env, servers = make_env(n_strips=4)
    try:
        ids = task_identifiers(env.cfg)
        train = task_ids(env.cfg, "train")
        st = alias_state(json.loads((env.root / "tasks" / f"{train[0]}.json").read_text()), env.secret)
        seg = st["neuroglancer"]["layers"][1]["segments"][0]
        assert ids[train[0]] == ids[seg] == ids[st["timestamp_utc"][:19]] == train[0]

        clean = harness_copy("trivial", env.root)
        assert scan_answers(clean, ids) == []
        (clean / "NOTES.md").write_text(f"{train[0]} was hard.\n")  # notes may name train tasks
        (clean / "util.py").write_text('"""See NOTES.md."""\n# state["task_id"] in a comment\n')
        assert scan_answers(clean, ids) == []
        bad = env.root / "bad"
        shutil.copytree(clean, bad)
        (bad / "lookup.py").write_text('def f(state):\n    return state.get("task_id")\n')
        (bad / "answers.json").write_text(json.dumps({seg: [1, 2, 3]}))
        (bad / "reader.py").write_text('open("NOTES.md").read()\n')
        whats = {h["what"] for h in scan_answers(bad, ids)}
        assert whats == {"reads the task id", f"names train task {train[0]}", "reads NOTES.md"}, whats

        ev = Evaluator(env.cfg, LocalRunner(env.world_socket, env.llm_socket), CachedLookup(env.backend), truth=env.truth)
        pdir = env.root / "probe"
        srv = ProbeServer(ev, pdir, "s1", train, 5.0, env.root / "runs/probe/s1", max_task_runs=3, identifiers=ids).start()
        try:
            r = _probe(pdir, bad, train[:1])
            assert "refused" in r["error"] and r["probe_task_runs_left"] == 3 and not (env.root / "runs/probe/s1").exists()
            r = _probe(pdir, clean, train[:2])
            assert "error" not in r and len(r["tasks"]) == 2 and r["probe_task_runs_left"] == 1
            r = _probe(pdir, clean, train[:2])
            assert "task-run cap" in r["error"] and r["probe_task_runs_left"] == 1
        finally:
            srv.stop()
    finally:
        close_env(env, servers)


def test_network_scan_ignores_variables_named_like_commands(tmp_path):
    """`if nc > 1:` (a component count) stopped the split-only loop for 9 h as a "network command"."""
    from outer.sandbox import scan_harness

    (tmp_path / "a.py").write_text("nc = 3\nif nc > 1:\n    x = nc + 1\nfor i in range(nc - 1):\n    f(nc, 2)\n"
                                   "ok = ssh in hosts\n")
    assert scan_harness(tmp_path) == []
    (tmp_path / "b.py").write_text("import os\nos.system('nc -z host 80')\nos.system('curl https://x')\n")
    assert [h["line"] for h in scan_harness(tmp_path)] == [2, 3]
