"""Candidate replacements for split tasks that a person found to contain glia (user request, 2026-11-30).

The tag filter of build/replace_edits.py (a root tagged glia / not a neuron / trachea in
neuron_information_v2 at materialization 783) missed 16 split tasks that the user flagged by eye
(data/glia_flagged.json, from runs_split/glia_review/). This script:

- ``--check``: for every current split operation, where its two sides (source and sink supervoxels) end
  up at 783 and whether those roots are classified neurons (hierarchical_neuron_annotations), proofread
  neurons, tagged, or have a nucleus; compared with the flagged ones, to pick an automatic screen.
- default: continues the source sampler's draw (build/replace_splits.py, seed 42) past every operation
  already used or replaced, and keeps the next eligible splits that survived to 783, are not tagged
  non-neurons, pass the screen chosen with --check, and build a clean truth record, until it has
  ``--per-flagged`` candidates per flagged task. Each flagged task's candidates are meant for its split
  (train / val / test). Writes truth/<operation_id>.json for each candidate and
  data/glia_candidates.json (candidates in draw order, the split each is meant for, the screen's
  values). It does not change data/splits.json, the CSV, tasks/ or tasks/index.json: the user first
  reviews the candidates' renders, then the chosen ones replace the flagged tasks.
- ``--add-tasks``: gives each candidate a task id and seed (truth/glia_candidate_map.json) and writes
  its task file to tasks/candidates/<task_id>.json (same format and leak checks as build/build_states.py).
  They are kept apart from tasks/<task_id>.json and truth/task_map.json, which build/build_states.py
  rebuilds from data/splits.json (it would delete them), and from tasks/index.json, so no evaluation
  runs them. When the chosen ones join the splits, their entries move into truth/task_map.json, so they
  keep these task ids.

    .venv/bin/python -m build.glia_candidates --check
    .venv/bin/python -m build.glia_candidates [--per-flagged 2]
- ``--swap``: replaces each flagged task, one for one within its split, by the split's remaining
  candidates in draw order (skipping those the user rejected, ``user_rejected`` in
  data/glia_candidates.json): writes data/operations_v4.csv (each flagged row swapped for its
  replacement) and data/splits.json version 4 (the replacement takes the flagged operation's slot), and
  moves the chosen candidates' entries from truth/glia_candidate_map.json into truth/task_map.json so
  they keep their task ids. Then point config.yaml at the new CSV and run build/build_states.py.

    .venv/bin/python -m build.glia_candidates --add-tasks
    .venv/bin/python -m build.glia_candidates --swap
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any

import numpy as np

from build.build_truth import build_one
from build.replace_splits import SAMPLER, Graph, eligible_split, operation_type, survived, unique_ids
from outer.config import load_config

CANDIDATES_VERSION = "1"


def side_roots(cg: Any, sources: list[int], sinks: list[int], t: datetime) -> tuple[set[int], set[int]]:
    s = set(map(int, cg.get_roots(np.asarray(sources, dtype=np.uint64), timestamp=t)))
    k = set(map(int, cg.get_roots(np.asarray(sinks, dtype=np.uint64), timestamp=t)))
    return s - {0}, k - {0}


class Tables:
    """Root-id sets of the public annotation tables at the check materialization."""

    def __init__(self, client: Any, version: int, exclude_regex: str):
        def q(table: str, cols: list[str] | None) -> Any:
            for attempt in range(4):  # the materialization server answers 502 now and then
                try:
                    kw = {"select_columns": cols} if cols else {}
                    return client.materialize.query_table(table, materialization_version=version, **kw)
                except Exception as e:  # noqa: BLE001
                    print(f"  {table}: {type(e).__name__}: {str(e)[:120]}; retry {attempt + 1}", flush=True)
                    time.sleep(10 * (attempt + 1))
            raise SystemExit(f"could not read {table}")

        # a reference table (rows point at neurons through target_id): all columns, the label is cell_type
        hna = q("hierarchical_neuron_annotations", None)
        self.classified = set(map(int, hna.pt_root_id))
        self.super_class = {int(r): c for r, c, k in zip(hna.pt_root_id, hna.cell_type, hna.classification_system,
                                                          strict=True) if k == "super_class"}
        self.proofread = set(map(int, q("proofread_neurons", ["pt_root_id"]).pt_root_id))
        info = q("neuron_information_v2", ["pt_root_id", "tag"])
        self.tagged = set(map(int, info[info.tag.str.contains(exclude_regex, flags=re.I, na=False)].pt_root_id))
        self.nucleus = set(map(int, q("nuclei_v1", ["pt_root_id"]).pt_root_id))

    def side(self, roots: set[int]) -> dict[str, Any]:
        return {"roots": sorted(str(r) for r in roots), "classified": bool(roots & self.classified),
                "proofread": bool(roots & self.proofread), "tagged": bool(roots & self.tagged),
                "nucleus": bool(roots & self.nucleus),
                "super_class": sorted({self.super_class[r] for r in roots if r in self.super_class})}


def screen(features: dict[str, Any]) -> bool:
    """Both sides of the cut end, at 783, in classified neurons (set after --check, 2026-11-30)."""
    return features["source"]["classified"] and features["sink"]["classified"]


def features_of(cg: Any, tab: Tables, sources: list[int], sinks: list[int], t_check: datetime) -> dict[str, Any]:
    s, k = side_roots(cg, sources, sinks, t_check)
    return {"source": tab.side(s), "sink": tab.side(k)}


def load_flagged(cfg: Any) -> dict[str, str]:
    """task_id -> split, from data/glia_flagged.json."""
    doc = json.loads((cfg.root / "data" / "glia_flagged.json").read_text())
    return {t: split for split in ("train", "val", "test") for t in doc[split]}


def add_tasks(cfg: Any) -> None:
    import secrets

    from build.build_states import check_state, make_state, new_task_id

    doc = json.loads((cfg.root / "data" / "glia_candidates.json").read_text())
    map_path = cfg.root / "truth" / "glia_candidate_map.json"
    cmap = json.loads(map_path.read_text())["operations"] if map_path.exists() else {}
    tm = json.loads((cfg.root / "truth" / "task_map.json").read_text())
    used = {v["task_id"] for part in ("operations", "negatives") for v in tm[part].values()}
    used |= {v["task_id"] for v in cmap.values()}
    out_dir = cfg.root / "tasks" / "candidates"
    out_dir.mkdir(parents=True, exist_ok=True)
    for c in doc["candidates"]:
        op = c["operation_id"]
        if op not in cmap:
            cmap[op] = {"task_id": new_task_id(used), "seed": secrets.randbits(32), "split": c["split"]}
        truth = json.loads((cfg.root / "truth" / f"{op}.json").read_text())
        state = make_state(cmap[op]["task_id"], cmap[op]["seed"], truth, cfg["flywire"]["em_source"])
        problems = check_state(state, truth)
        if problems:
            raise SystemExit(f"candidate {op}: {problems}")
        (out_dir / f"{cmap[op]['task_id']}.json").write_text(json.dumps(state, indent=1) + "\n")
    map_path.write_text(json.dumps({"glia_candidate_map_version": CANDIDATES_VERSION, "operations": cmap},
                                   indent=1) + "\n")
    by_split: dict[str, list[str]] = {}
    for v in cmap.values():
        by_split.setdefault(v["split"], []).append(v["task_id"])
    (out_dir / "index.json").write_text(json.dumps({"glia_candidates_version": CANDIDATES_VERSION,
                                                    **{k: sorted(v) for k, v in by_split.items()}}, indent=1) + "\n")
    print(json.dumps({k: len(v) for k, v in by_split.items()}))


SPLITS_VERSION = "4"  # 4: split tasks flagged as glia by the user replaced (build/glia_candidates.py)


def swap(cfg: Any) -> None:
    from build.replace_splits import FIELDS
    from outer.config import sha256_file

    cand = json.loads((cfg.root / "data" / "glia_candidates.json").read_text())
    cmap_path = cfg.root / "truth" / "glia_candidate_map.json"
    cmap = json.loads(cmap_path.read_text())
    tm_path = cfg.root / "truth" / "task_map.json"
    tm = json.loads(tm_path.read_text())
    op_of = {v["task_id"]: op for op, v in tm["operations"].items()}
    flagged = cand["flagged"]
    mapping: dict[str, str] = {}
    for split in ("train", "val", "test"):
        old = sorted((op_of[t] for t, s in flagged.items() if s == split), key=int)
        new = [c for c in cand["candidates"] if c["split"] == split and not c.get("user_rejected")]
        if len(new) < len(old):
            raise SystemExit(f"{split}: {len(new)} candidates left for {len(old)} flagged tasks")
        for o, c in zip(old, new, strict=False):  # draw order
            if c["operation_id"] not in cmap["operations"]:
                raise SystemExit(f"candidate {c['operation_id']} has no task id (run --add-tasks)")
            mapping[o] = c["operation_id"]
            c["chosen_for"] = {"operation_id": o, "task_id": tm["operations"][o]["task_id"]}
    rows_new = {c["operation_id"]: c["row"] for c in cand["candidates"]}
    cur_csv = cfg.path("data.operations_csv")
    with open(cur_csv, newline="") as f:
        cur_rows = list(csv.DictReader(f))
    out_csv = cfg.root / "data" / "operations_v4.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows_new[mapping[r["operation_id"]]] if r["operation_id"] in mapping else r for r in cur_rows)
    sp_path = cfg.root / "data" / "splits.json"
    old_sp = json.loads(sp_path.read_text())
    doc = {"splits_version": SPLITS_VERSION, "seed": old_sp["seed"],
           "operations_csv": "data/operations_v4.csv", "operations_csv_sha256": sha256_file(out_csv),
           **{k: sorted((mapping.get(o, o) for o in old_sp[k]), key=int) for k in ("train", "val", "test")},
           "replaced": mapping,
           "replacement_rule": ("split tasks the user flagged as glia by eye (data/glia_flagged.json) were replaced, "
                                "one for one within their split, by the split's next candidates in the source "
                                "sampler's draw order (data/glia_candidates.json: survived to 783, not tagged, both "
                                "sides of the cut classified neurons at 783), skipping candidates the user rejected"),
           "previous": {k: old_sp[k] for k in old_sp if k not in ("train", "val", "test")}}
    types = {r["operation_id"]: r["operation_type"] for r in csv.DictReader(open(out_csv, newline=""))}
    doc["counts"] = {k: {t: sum(types[o] == t for o in doc[k]) for t in ("merge", "split")}
                     for k in ("train", "val", "test")}
    sp_path.write_text(json.dumps(doc, indent=1) + "\n")
    for n in mapping.values():  # the chosen keep their candidate task ids; the flagged leave on rebuild
        tm["operations"][n] = cmap["operations"].pop(n)
    tm_path.write_text(json.dumps(tm, indent=1) + "\n")
    cmap_path.write_text(json.dumps(cmap, indent=1) + "\n")
    (cfg.root / "data" / "glia_candidates.json").write_text(json.dumps(cand, indent=1) + "\n")
    for n in mapping.values():
        (cfg.root / "tasks" / "candidates" / f"{tm['operations'][n]['task_id']}.json").unlink(missing_ok=True)
    print(json.dumps({"replaced": mapping, "counts": doc["counts"],
                      "operations_csv_v4_sha256": doc["operations_csv_sha256"]}, indent=1))


def main(argv: list[str] | None = None) -> None:
    from caveclient import CAVEclient

    from services.world.server import FlyWireBackend

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--add-tasks", action="store_true")
    ap.add_argument("--swap", action="store_true")
    ap.add_argument("--per-flagged", type=int, default=2)
    ap.add_argument("--no-screen", action="store_true", help="keep candidates whatever the screen says")
    ap.add_argument("--max-candidates", type=int, default=400_000)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    cfg = load_config()
    if args.add_tasks:
        add_tasks(cfg)
        return
    if args.swap:
        swap(cfg)
        return
    neg = cfg["negatives"]
    client = CAVEclient(cfg["flywire"]["datastack"])
    cg = client.chunkedgraph
    version = int(neg["check_materialization"])
    t_check = client.materialize.get_timestamp(version)
    tab = Tables(client, version, str(neg["exclude_tag_regex"]))
    flagged = load_flagged(cfg)
    task_map = json.loads((cfg.root / "truth" / "task_map.json").read_text())["operations"]
    op_of = {v["task_id"]: op for op, v in task_map.items()}
    missing = [t for t in flagged if t not in op_of]
    if missing:
        raise SystemExit(f"not edit tasks: {missing}")

    if args.check:
        rows = []
        for op, v in task_map.items():
            tr = json.loads((cfg.root / "truth" / f"{op}.json").read_text())
            if tr["operation_type"] != "split":
                continue
            f = features_of(cg, tab, tr["source_supervoxels"], tr["sink_supervoxels"], t_check)
            rows.append({"task_id": v["task_id"], "split": v["split"], "flagged": v["task_id"] in flagged,
                         "screen": screen(f), **{f"{s}_{k}": f[s][k] for s in ("source", "sink")
                                                for k in ("classified", "proofread", "nucleus", "super_class")}})
        for fl in (True, False):
            g = [r for r in rows if r["flagged"] == fl]
            print(f"flagged={fl}: n={len(g)}, pass screen {sum(r['screen'] for r in g)}, "
                  f"both classified {sum(r['source_classified'] and r['sink_classified'] for r in g)}, "
                  f"one classified {sum(r['source_classified'] != r['sink_classified'] for r in g)}, "
                  f"none classified {sum(not r['source_classified'] and not r['sink_classified'] for r in g)}, "
                  f"any proofread {sum(r['source_proofread'] or r['sink_proofread'] for r in g)}, "
                  f"both nucleus {sum(r['source_nucleus'] and r['sink_nucleus'] for r in g)}")
        for r in rows:
            if r["flagged"]:
                print("  flagged", r)
        return

    # the draw, past every operation used so far (current CSV, and every one replaced before)
    with open(cfg.path("data.operations_csv"), newline="") as f:
        used = {int(r["operation_id"]) for r in csv.DictReader(f)}
    sp = json.loads((cfg.root / "data" / "splits.json").read_text())
    used |= {int(o) for o in sp.get("replaced", {})}
    used |= {int(o) for o in sp.get("previous", {}).get("replaced", {})}
    used |= {int(o) for o in sp.get("sampler", {}).get("rejected", {})}
    need = args.per_flagged * len(flagged)
    backend = FlyWireBackend(cfg["flywire"]["datastack"], cfg["flywire"]["em_source"], cfg.path("world.cache_dir"))
    seg_res = np.asarray(cg.segmentation_info["scales"][0]["resolution"], dtype=float)
    seg_source = client.info.segmentation_source()
    g = Graph(cfg["flywire"]["datastack"])
    thr = SAMPLER["l2_count_threshold"]
    found: list[dict[str, Any]] = []
    rejected: dict[str, str] = {}
    considered = 0
    ids = unique_ids(SAMPLER["seed"], SAMPLER["min_operation_id"], SAMPLER["max_operation_id"])
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        while len(found) < need:
            batch = [next(ids) for _ in range(32)]
            considered += len(batch)
            if considered > args.max_candidates:
                raise SystemExit(f"candidate limit reached; found {len(found)} of {need}")
            details = {int(k): v for k, v in cg.get_operation_details(batch).items()}
            cands = [(op, details[op]) for op in batch if op in details and op not in used
                     and operation_type(details[op]) == "split"]
            rows = list(pool.map(lambda c: eligible_split(g, c[0], c[1], thr), cands))
            for (op, d), row in zip(cands, rows, strict=True):  # draw order
                if row is None or len(found) >= need:
                    continue
                if not survived(cg, d, t_check):
                    rejected[str(op)] = "split did not survive"
                    continue
                f = features_of(cg, tab, d["source_ids"], d["sink_ids"], t_check)
                if f["source"]["tagged"] or f["sink"]["tagged"]:
                    rejected[str(op)] = "tagged non-neuron"
                    continue
                if not args.no_screen and not screen(f):
                    rejected[str(op)] = "screen: a side is not a classified neuron at 783"
                    continue
                r = {**row, "before_root_ids": json.loads(row["before_root_ids"]),
                     "after_root_ids": json.loads(row["after_root_ids"])}
                truth, problems = build_one(r, d, cg, backend, seg_res, seg_source)
                if problems:
                    rejected[str(op)] = f"truth problems {problems}"
                    continue
                found.append({"operation_id": str(op), "truth": truth, "row": row, "features": f})
                print(f"  candidate {len(found)}/{need}: split {op}", flush=True)

    # candidates in draw order, dealt to the flagged tasks' splits (each flagged task gets per_flagged)
    slots = [split for t, split in sorted(flagged.items(), key=lambda x: ("train", "val", "test").index(x[1]))
             for _ in range(args.per_flagged)]
    truth_dir = cfg.root / "truth"
    out = []
    for c, split in zip(found, slots, strict=True):
        (truth_dir / f"{c['operation_id']}.json").write_text(json.dumps(c["truth"], indent=1) + "\n")
        out.append({"operation_id": c["operation_id"], "split": split, "row": c["row"], "features": c["features"]})
    doc = {"candidates_version": CANDIDATES_VERSION, "flagged": flagged, "per_flagged": args.per_flagged,
           "screen": None if args.no_screen else screen.__doc__, "candidates": out,
           "sampler": {**SAMPLER, "ids_drawn": considered, "rejected": rejected}}
    (cfg.root / "data" / "glia_candidates.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({"candidates": [(c["operation_id"], c["split"]) for c in out], "ids_drawn": considered,
                      "rejected": len(rejected)}, indent=1))


if __name__ == "__main__":
    main()
