# Progress

| Phase | Status | Notes |
|---|---|---|
| 0. Scaffold | done | CSV pinned (sha256 `00a51c046bee2682…`), splits 100/50/50 stratified, seed 0 |
| 1. Truth and tasks | done | 200 edits (operations_v3) + 800 proofread-neuron negatives; 1000 task files pass the leak checks |
| 2. `world` service | done | fake-backend tests + live check on 2 train tasks |
| 3. `llm` proxy | done | fake-upstream tests: streaming, usage, caps, allowlist, transcripts |
| 4. Evaluate and score | done | oracle 100% / offset 0% / trivial harness on all train tasks, in Apptainer; real-data oracle 95/100 |
| 5. Round 0 | to redo | old run (h000-h004, old tasks) archived 2026-11-22; restart from scratch |
| 6. The loop | code done, dry run passed | waiting for `budget_usd.total` |
| 7. Final evaluation | code ready | not run |

Tests: `.venv/bin/python -m pytest -q` → 72 passed, 5 skipped (live); `--live` → 5 passed (2026-11-20).

## Phase 0 (2026-11-17)

- `data/operations.csv` copied from flywire-edit-sampling at commit `05f9f38…`; hash checked at
  every `load_config()`. `build/make_splits.py` → `data/splits.json` (frozen; `--force` needed).
- Host Python: `.venv` from `anaconda3/2024.10` (Python 3.12; matches the sandbox image).

## Phase 1

- `build/build_truth.py`: operation details in batches of 40; pre-edit roots at T = op − 1 ms and
  post-edit roots at T + 2 ms, both checked against the CSV and the operation record (all 200 agree).
  Coordinates: recorded source/sink coordinates are in 16 × 16 × 40 nm segmentation voxels; edit
  center = mean of all source and sink points × that resolution. Matches the sampling repo's
  `edit_center_nm` (checked on 2 operations).
- **Finding: two 2019 operations (1703 split, 4557 merge) store float64 coordinates as raw 64-bit
  integers** (~4.7e18). The sampling repo's center for them is garbage. `build_truth` decodes them
  back to floats (`coords_decoded_from_float64_bits: true`); the decoded points land in the recorded
  supervoxels' chunks (one exact supervoxel match). Without this, those 2 tasks would be unscoreable.
- Coordinate check (supervoxel under each recorded point at base resolution): all points on the
  pre-edit roots for 66/100 merges and 75/100 splits. Recorded clicks often sit a few voxels off
  the segment, which is why the real-data oracle snaps to the edited supervoxels.
- Merge clicks are close together (median 0.45 µm apart) but 13/100 are > 2 µm apart and 4/100
  > 4 µm. For those few, the center (the midpoint) may be > 2 µm from one segment: a likely
  unhittable task under the scoring rule. This is part of the accepted noise.
- `build/build_states.py`: random task IDs (`t_` + 8 hex) and shuffle seeds in `truth/task_map.json`;
  `tasks/index.json` lists task IDs per split (so `outer/` never needs truth/ to find a split).

## Phase 2

- Unknowns settled (live, `flywire_fafb_public`): meshes of historical roots work (graphene
  manifest); `level2_chunk_graph` works for historical roots; **there is no L2 cache**, so
  `l2_positions` = centroid of each L2 node's own mesh fragment (~97% have one; the rest get their
  graph chunk's center with `approximate=True`). 5,164 fragments fetch in ~7 s; cached in SQLite.
- EM: the 4 nm level has missing chunks (read as 0); 8 nm and coarser are fine. Documented in API.md.
- Root validity at T = created ≤ T and `is_latest_roots(timestamp=T)`.
- `l2_positions` accepts only L2 ids that `l2_graph` returned for the same task: otherwise a harness
  could probe for L2 ids created by the future edit.
- Refused: unknown endpoints (lineage, operations, latest roots, timestamps, merge/split, ...), any
  non-POST method, any timestamp-like field anywhere in a request, roots not valid at T. Every
  request is logged with its task (`runs/world_requests.jsonl`), before the reply is sent.

## Phase 3

- Run tokens and world tokens are HMAC-signed (`services/tokens.py`); the secret never enters a
  container. Run token = owner, dollar cap, model allowlist, optional group + group cap (the
  meta-agent's probe budget), and the transcript directory.
- Cap rule: a request is refused (HTTP 402, `budget_exceeded`) if spent + in-flight reservations +
  its worst case (estimated input at the 5-minute cache-write price + `max_tokens` × output price)
  would exceed the cap. So the cap is never exceeded, even with concurrent requests.
- Also refused, to keep the sandbox off the web and the model allowlist tight: server-side tools
  (web search/fetch, code execution, ...), `mcp_servers`, `container`, `fallbacks`, `inference_geo`,
  `service_tier`, fast mode.
- Prices: explicit per field in config.yaml. **PLAN.md's "cache read = 0.1 × input" is outdated for
  Opus 5.5: cache reads are $0.20/M (0.05 ×)**; 1-hour cache writes are 2 × input.
- Transcripts: base64 images are saved to `media/` and referenced; a request that continues the
  previous conversation stores only its new messages (`messages_from`).

## Phase 4

- **Sandbox (Section 7, vis-node variant, chosen deliberately):** containers run on della-vis1 with
  `apptainer exec --containall --net --network none`: no interface but loopback, so no internet and
  no cluster network. The two services are bound in as Unix sockets; a relay inside exposes the
  proxy on 127.0.0.1 for the SDK and the Claude Code CLI. This is stricter than the compute-node
  design and needs no Slurm queue (the `cpu` partition had 0 idle nodes). Compute → vis-node
  connectivity was therefore not tested; it is not needed.
- Verified in the container: truth/, the CSV, tasks/index.json, config.yaml, the ledger, the venv,
  the CAVE secret, the API key file, and the token secret are unreadable; TCP connects fail; the
  only credential in the environment is the run token.
- `evaluate.py`: one fresh container per task, resumable (finished `score.json` is skipped; an
  unfinished task is rerun under a new attempt owner), parallel (`limits.parallel_tasks`, 8).
- Real-data check (`tests/test_live.py`, no Claude calls): an oracle that snaps to the edited
  supervoxels near the true center hits **95/100 train tasks** (2 misses are the wide-click merges
  above; 3 have the edited supervoxels > 3 µm from the center).

## Phases 5-6 (code; dry run only)

- `create.py` / `revise.py`: the meta-agent is the Claude Agent SDK 0.2.183 (bundled Claude Code
  CLI) in the sandbox, tools Read/Write/Edit/Bash/Glob/Grep/TodoWrite, no web tools, model
  `claude-opus-5-5` for every role, `bypassPermissions` inside the container, 4 h wall limit.
- `score_train` is file-based: it snapshots `/work/harness` into `/probe/requests/`; the host
  evaluates it on the requested train tasks in fresh containers (probe budget = group cap) and
  writes the results back. No extra network service.
- `feedback.py` checks that no val/test task ID appears anywhere in the packet.
- Dry run (`tests/test_meta.py`): the real CLI in the sandbox, driven by a scripted fake upstream,
  wrote h000, ran `score_train`, the loop evaluated h000 on train and val, built feedback, ran a
  revise round, and rejected the unchanged h001. Zero API spend.
- Claude Code requests `max_tokens` = 128000 (worst case $2.56). Fine for the meta-agent's $30
  cap; TASK.md tells harness authors to set `CLAUDE_CODE_MAX_OUTPUT_TOKENS` if they embed it.

## Phase 5 result (2026-11-17)

- `outer.create --yes` → h000 in 40 min: meta $2.78 (54 requests), probes $3.70. h000 on all 100
  train tasks (its last probe, identical code): **42/100, merge 41/50, split 1/50**, $0.83 total
  (~$0.017 per split task, $0 per merge task), max 71 s per task. No scan hits, no world refusals.
- Splits: mean distance 53.5 µm (median 41 µm) from the true edit. In 22/50 split tasks h000's
  Claude call stops at its own `max_tokens=600` (thinking uses part of it), the JSON never closes,
  and h000 silently falls back to its heuristic. A harness bug for the meta-agent to fix (rule 5).
- Session folders are ~0.9 GB, almost all the meta-agent's own `/work/.tmp` (cached features).

## Outer-harness fixes for long runs (2026-11-17)

- The loop evaluates a round whose meta session already finished (`finished_session`) instead of
  starting it again: round 0 run by `outer.create`, or a loop stopped during evaluation.
- Ctrl-C, SIGTERM and SIGHUP stop the containers too (`install_stop_handlers`); before, containers
  ran on in their own process groups (a meta session for up to 4 h). An interrupted task records
  nothing and reruns on resume.
- If the world service or the proxy stops, evaluation stops and records nothing (`ServicesDown`),
  instead of scoring every task as the harness's crash; evaluation refuses to start without them.

## Negative tasks, opaque ids, proofreading guide (2026-11-17, user request)

- **Negative (no-edit) tasks** (`build/build_negatives.py`, `truth/negatives/`): each operation shown
  just after its edit (T_post = edit time + 1 ms), with right answer `none`. A merge gives a `no_split`
  task (the merged segment), a split a `no_merge` task (the two pieces). Each goes to its source
  operation's split, so splits are unchanged. Checked against the public materialization 783 (the
  published connectome; all 200 operations are older):
  - the edit survived: 93/100 merges, 83/100 splits. **So 7 merge and 17 split edit tasks are edits
    that were later undone or redone** (possibly wrong labels; left unchanged, for the user to decide);
  - `no_split` also needs nothing split off the segment later (all 20,000 sampled supervoxels still on
    one root): only 31 of 93 qualify (50 at >= 99%, 69 at >= 95%). The rest still held a false merge,
    so "no split needed" would be a wrong label. `no_merge`: 83 (all surviving splits).
  - (Before the split replacement below:) 114 negatives: train 51 (13 no_split + 38 no_merge), val 33 (11 + 22), test 30 (7 + 23). Task
    files: train 151, val 83, test 80 (`tasks/index.json` lists the negatives under `negative`).
- **Scoring (score_version 2):** a negative is a hit only for `none`; any edit is `edit_not_needed`.
  Every task counts the same; the keep rule uses total val hits (now over 83 tasks). Summaries and the
  report break results down by kind (`merge`, `split`, `no_merge`, `no_split`).
- **Opaque ids (world API 2, `services/aliases.py`):** FlyWire numbers roots and L2 nodes from
  counters, so raw ids reveal creation time. The two pieces of a split have ids 256 apart in 54/100
  operations (pre-merge pairs: 4/100), so a harness could answer most `no_merge` tasks from the ids
  alone. Every task now sees root and L2 ids through a keyed 64-bit permutation (per task, per id kind);
  the outer harness hands harnesses and the meta-agent aliased task states. Supervoxel ids are
  unchanged (no edit time in them).
- **Proofreading guide:** the user's "Fly Connectome Proofreading — Base Instructions for Agents"
  transcribed to `outer/prompts/proofreading_guide.md`, with a note on top saying what applies here
  (no edits, frozen time, only the world API's data, opaque ids, one decision per task). Copied to
  `/work/docs/` for the meta-agent; TASK.md (version 2, with a "Changes" section) and both meta
  prompts point to it. The meta-agent decides what to pass on to the inner harness.
- h000 was written for task version 1 and never answers `none`; round 1 sees the new TASK.md.
- CLAUDE.md rule 3 reworded: negatives show post-edit roots by design (never next to the same edit's
  pre-edit roots), and nobody outside the services sees raw root or L2 ids.

## Splits replaced: 100 surviving splits (2026-11-18, user request)

- The 17 split operations whose edit did not survive to materialization 783 (sources and sinks back
  on one root; e.g. 407653, re-merged by the same proofreader 25 minutes later) are replaced by the
  next surviving splits of the source's own sampler (`build/replace_splits.py`). It replays
  flywire-edit-sampling's draw (seed 42, IDs 1..3,000,000, same eligibility filter: one root before,
  the two operation roots after, >= 100 L2 chunks each), checks that the first 100 eligible splits
  are exactly the original 100 (they are, after 13,024 IDs), and continues to 100 surviving ones
  (14,784 IDs, 118 eligible, 1 more non-survivor skipped). All 17 build clean truth records.
- Each replacement takes the replaced split's slot (train 12, val 3, test 2), so split sizes,
  stratification and the merges are unchanged; the other 183 tasks keep their task IDs.
  `data/operations_v2.csv` (sha256 `43828137…`) is the new configured CSV; `data/operations.csv` is the
  untouched source copy. `data/splits.json` version 2 records the mapping and the sampler settings.
- Merges are unchanged: 7 of 100 did not survive (not replaced; ask the user).
- Now: 131 negatives (all 100 splits give a `no_merge` task; 31 `no_split`). Task files: train 163
  (100 edit + 50 no_merge + 13 no_split), val 86 (50 + 25 + 11), test 82 (50 + 25 + 7).
- Checks: the real-data snap oracle hits 159/163 train tasks (merge 47/50, split 49/50, no-edit
  63/63); offline tests 67 passed; live tests 5 passed.

## Proofread-neuron negatives, per-kind score, test every round, glia out (2026-11-20, user request)

- **Old negatives removed** (negative_version 1: the state just after an edit). **New negatives**
  (`build/build_negatives.py`, negative_version 2), from `proofread_neurons` at materialization 783:
  - `no_merge` (400): two proofread neurons sharing >= 5 synapses (A->B + B->A, `synapses_nt_v1`,
    cleft_score > 50, no autapses); median 8 synapses (range 5-176).
  - `no_split` (400): one proofread neuron.
  - Glia out: every proofread neuron has a neuron super_class (none is glia); 137 more tagged "not a
    neuron" / glia / trachea in `neuron_information_v2` are dropped. Also dropped: the 305 neurons
    holding one of the 200 edits, and every edit root. Each neuron used once (no neuron in two splits).
  - **Dating:** T = a random edit time of the matching type (merge times for no_merge, split times for
    no_split) +- 14 days, strictly inside the edit range, in whole milliseconds; only neurons whose 783
    root existed before T. Quantiles match the edit tasks (medians: no_merge 2022-01 vs merge 2021-09;
    no_split 2022-02 vs split 2022-01). **Leak found and fixed:** CAVE edit times are whole
    milliseconds, so the first build's microsecond digits marked 790/800 negatives; `build_states`
    now refuses finer-than-ms negative times.
  - Splits (user): 200 / 100 / 100 per kind. Tasks: train 500 (100 edit + 400 negative), val 250
    (50 + 200), test 250 (50 + 200). index_version 3, task_map_version 3.
  - **Size cue (for the user):** sampled L2-chunk medians: split 667 vs no_split 141; merge larger
    segment 645 vs no_merge 287. Negatives are smaller, so "big single segment -> split" is a possible
    shortcut (edit segments were sampled with >= 100 L2 chunks per side, and a false merge holds two
    cells). Not corrected.
- **Glia in edit tasks:** 16 of the 200 edits sat on a root tagged not a neuron / glia / trachea at 783
  (2 merges of two such pieces; 14 splits cutting one off a neuron). Replaced (user) by
  `build/replace_edits.py`: replays the source sampler for merges and splits (reproduces the original
  100 + 100 exactly), takes the next eligible operations that are clean (splits: also survived), in
  each replaced one's slot. `data/operations_v3.csv` (sha256 `cc5a2dad…`), `data/splits.json`
  version 3. Now 0 edits on a tagged root; 2 (632411, 1715495) sit on roots with no annotation at all
  (untagged fragments; left in).
- **Scoring (score_version 3):** score = mean of the per-kind hit rates (merge, split, no_merge,
  no_split); "always none" = 50%. Keep rule (loop_version 2): val score gain >= 2 pp
  (`loop.accept_min_gain_pp`), paired on the same tasks.
- **Test every round** (`loop.evaluate_test_every_round`, user): every evaluated harness also runs on
  test; recorded in loop_state and report.md only. `decide()` reads val only; feedback (version 2)
  carries no test result, even aggregate (tested). `--final` reuses the per-round test runs.
  CLAUDE.md rule 7 and PLAN.md updated.
- TASK.md version 3 (new negatives described without the selection rule; per-kind score);
  meta_revise.md version 3; config_version 2; report_version 3.
- h001-h004 and runs/ are from the old tasks; not re-evaluated (user: optimization restarts from
  scratch on the new data). Move `runs/loop_state.json` (and old `runs/h*`) aside before restarting.
- Checks: offline tests 72 passed; live tests 5 passed (snap oracle 40/40 on the first 40 train tasks).

## Probe leak closed; old run archived; budget reset (2026-11-22, user request)

- **Leak:** `score_train` and the feedback reported each task's distance to the true edit location.
  h003/h004 ran $0 probe harnesses at known points and trilaterated every train answer exactly
  (`dev/true_locations_train.json`). Now probes report only task, kind, action, hit, miss reason,
  cost, time and tokens (`evaluate.PROBE_FIELDS`, eval_version 2); feedback score.json files and
  summaries are sanitized (`feedback.meta_score` / `meta_summary`, feedback_version 3: no
  distance, no `point_roots_at_t` raw root ids); TASK.md version 4 says so. Hit/miss itself still
  carries a little location information (within R or not); accepted.
- **Archived** to `archive/old_tasks/` (gitignored; README there): harnesses h000-h004, their runs,
  meta sessions, probes, feedback, loop state, report, service logs, and `ledger.jsonl` (~$109).
  Services restarted (fresh proxy totals). `harnesses/` and the ledger start empty.
- **Budget:** `budget_usd.total` $500 with $0 spent.
- Checks: offline tests 72 passed.

## Live monitor dashboard (2026-11-22, user request)

- https://claude.ai/artifact/2PNoxacWfZBZwXqNLsGyEu (private): score by round (val/test/train, kept vs
  rejected), hit rate per kind, rounds table, and every task's result with a FlyWire Neuroglancer link
  (segments at the task's time, true location green, the harness's points red).
- `outer/dashboard_export.py` writes `runs/dashboard/{tasks,results,rounds,manifest}.json` from tasks/,
  runs/loop_state.json and runs/<harness>/<split>/*/score.json + decision.json (never truth/). For that,
  score.json now carries `true_location_nm_xyz` (score_version 4, written by outer/score.py); feedback
  and score_train pass only whitelisted fields, so the meta-agent never sees it (tested).
- Refresh: a session cron job (every 10 min, this Claude session only, expires after 7 days) runs the
  export and uploads only changed files; `runs/dashboard/synced.json` records what was uploaded.
- The dashboard holds raw root ids and true locations: share it only with people who may see them.

## Run paused in round 8; split focus; looser keep rule; restart from h007 (2026-11-23, user request)

- Rounds 0-7: h000 stayed best (val 68.0%). Every harness answered `none` on every 1-segment task
  (split 0/25 val in all rounds); revisions gained +0.5 to +0.8 pp val, below the 2-pp bar.
- `meta_revise.md` version 4: points the meta-agent at splits (largest headroom), suggests Claude on
  EM/segmentation renders, and asks it to use its session and probe budget.
- Keep rule (loop_version 3, config_version 3): keep if val gains >= 0.5 pp with train not dropping, or
  train gains >= 2 pp with val not dropping. Replayed on rounds 1-7 it keeps h002, h004, h006.
- Paused during round 8's meta session (no h008 written). `runs/loop_state.json` best set to h007 (user;
  recorded under `overrides`; the previous state is `runs/loop_state.before_restart_2026-11-23.json`).

## Meta-agent may start from any harness (2026-11-23, user request)

- Paused after round 9 (h009 kept: val 69.5%, +0.7 pp over h007; train 69.8%, test 67.8%). Revision
  sessions now get every earlier harness in `/work/past_harnesses/` (meta_version 3), and
  `meta_revise.md` version 5 says the meta-agent may start from any of them (it must say which in
  NOTES.md); the revision is still compared against the current best. Restarted from best = h009.

## Split-only run (2026-11-29, user request)

- The main run stopped after round 14 ($502 of $500; best h013: val 69.8%, val split 1/25, train split
  6/50). To test whether a harness can find *where* to split, a separate run on split tasks only
  (user: remove all no_split tasks; a fresh h000; same keep rule; $500).
- Run profiles (config_version 4): `OUTER_RUN=split_only` merges `run_profiles.split_only` over
  config.yaml. The `run` block sets the harness/run/feedback folders, a prompts folder, a ledger owner
  prefix (`split_only/`: every meta, probe and eval owner and proxy group; per-session caps and
  `budget_usd.total` count only this run's lines), and `kinds: [split]`.
- `task_ids()` filters by kind from the task file (1 or 2 segments) and the index's negative list
  (no truth/; matches truth/ on all 1000 tasks). The feedback leak check still covers val/test of all
  kinds. 50 train / 25 val / 25 test split tasks; score = split hit rate.
- Prompts `outer/prompts/split_only/{TASK.md, meta_create.md, meta_revise.md}` (prompt_version
  split-1): every task needs a split, `none` is always a miss; no references to the main run's harnesses.
  Round 0's prompt is now filled from config (`create.create_prompt`).
- Versions: config 4, loop 4 (state records `run`; a state from another run is refused), eval 3,
  meta 4, feedback 4, report 4, dashboard export 2.
- Split-run monitor: https://claude.ai/artifact/QiZCUuHXFsgyzFxG1jajUC (private), the main monitor's
  page adapted: outcome cards (hit, too far, sides not separated, off the segment, none, other), outcomes
  by round, median distance to the true cut, per-task table with distance. `OUTER_RUN=split_only
  .venv/bin/python -m outer.dashboard_export` writes `runs_split/dashboard/` (results now carry
  `distance_um`, user-only like the true location); a session cron job uploads changed files every 10
  min (`runs_split/dashboard/synced.json`). The main run's commit (fa137eb) was pushed before these changes.
- Task view (2026-11-30, user request): the split monitor's Examples section draws the chosen task (click a
  task id) as top (x, y) and side (x, z) projections centred on the true cut: hit radius, sources, sinks, and
  the scored midpoint (closest source-sink pair, as in outer/score.py). The Neuroglancer link now opens
  Spelunker (`graphene://middleauth+…/flywire_public`, CAVE sign-in) with the segment's 3D mesh (no EM slices
  in 3D), and true cut, hit radius, sources, sinks and the closest pair as separate annotation layers. Dashboard
  export 3 keeps sources and sinks apart and adds `radius_um`.

## Split-only round 0 aborted: probe oracle; answer scan and probe cap (2026-11-29, user request)

- First launch (services and loop in tmux `fw_services`; logs in runs_split/). After ~40 min the
  session's harness had a "DEV-ONLY probe mode" returning chosen points per `task_id`
  (`_probe_queries.json`); ~860 $0 score_train task runs used hit/miss as an oracle and located every
  train cut (`dev/train_labels.json`, 42/50 "hits"). Val/test were never exposed, but train scores
  (and the train arm of the keep rule) could be bought with memorized answers.
- User: stop, fix, restart round 0. Loop stopped (Ctrl-C; no containers left). The aborted session
  stays in runs_split/meta/round_000 ($2.38, counted in the run's budget); the restart is round_000_a1.
- Fixes (eval_version 4, meta_version 5, loop_version 5, config_version 5):
  - `evaluate.scan_answers`: a harness may not read `task_id`, may not read NOTES.md, and no file in it
    (text or binary; NOTES.md exempt) may contain a train task's id, time T (to the second, or unix
    seconds) or aliased segment id (`task_identifiers`). score_train refuses such a snapshot; a session
    whose final harness fails it is not ok (not copied to harnesses/, not evaluated).
  - `limits.probe_task_runs`: score_train task runs per session (split_only: 250 = 5 passes over 50
    train tasks; main: none).
  - The loop runs a create session again while there is no best harness (round 0 can now fail).
  - split TASK.md split-2 ("Rules": no task ids or per-task data in the harness; dev data in
    /work/dev/), meta prompts split-2 point to it. Test harness `trivial` no longer reads task_id.
  - Keep rule unchanged (user asked for the same rule); with the scan, train gains can no longer come
    from stored answers.
- The main run's h000-h014 would all fail the scan (they ship data/train_labels.txt, per-task data files);
  not used by the split run.

## Split-only run: reboot, then a scan false positive (2026-11-30)

- della-vis1 rebooted ~21:02 on 11-29, killing tmux (services, loop) during round_000_a1 ($0.97);
  restarted, round 0 ran as round_000_a2. Rounds 0-1: h000 val 0% / test 4%; h001 kept, val 4% / test 4%.
- Round 2's h002 (written ~00:00) hit the network scan on `if nc > 1:` (a variable); the loop waited at
  its "Evaluate it anyway?" prompt in tmux for ~9 h. User: fix the scan and evaluate. The "network
  command" pattern now needs the name followed by arguments, not an operator, bracket or keyword
  (`outer/sandbox.py`); the loop rescans an adopted harness (loop_version 6). Relaunched; h002
  evaluated. Ruff excludes harnesses_split/ and runs_split/ like harnesses/.
- A real scan hit still stops the loop at that prompt until someone answers.

## Glia in split tasks: 32 candidate replacements (2026-11-30, user request)

- The user flagged 16 split tasks as glia by eye (renders in runs_split/glia_review/; list in
  data/glia_flagged.json: train 4, val 8, test 4). The tag filter of build/replace_edits.py had missed them.
- `build/glia_candidates.py --check`: a screen "both sides of the cut end, at 783, in roots classified
  in hierarchical_neuron_annotations" passes 2 of the 16 flagged and 58 of the 84 others.
- Draw (source sampler, seed 42, past every operation used or replaced): the next 32 eligible splits that
  survived to 783, are not tagged non-neurons, pass the screen and build clean truth (24,128 ids drawn;
  rejected: screen 18, not survived 4, tagged 4). data/glia_candidates.json, truth/<op>.json.
  2 per flagged task, dealt in draw order: train 8, val 16, test 8.
- `--add-tasks`: task files in tasks/candidates/ (+ index.json there), ids in
  truth/glia_candidate_map.json. Not in tasks/index.json, data/splits.json or the CSV, so nothing evaluates
  them, and build/build_states.py does not delete them. Next: renders for review; the user deletes the
  ones that still show glia; the chosen ones replace the flagged tasks (splits.json, CSV v4, task_map
  entries moved from the candidate map, build_states). The screen favours cuts between two classified
  neurons (69% of current splits pass it), a mild shift in the task mix.

- Review: the user rejected 5 candidates as glia (val t_81a891ae, t_529b404c, t_1553e3d0, t_7252de27;
  train t_44426c7e; `user_rejected` in data/glia_candidates.json). Swap one for one in draw order (user):
  `--swap` wrote data/operations_v4.csv (sha256 4d44f1b3360badb6) and data/splits.json version 4; the
  chosen keep their candidate task ids (moved into truth/task_map.json); config_version 6 points at v4;
  build_states rebuilt 1000 task files, 0 problems. Flagged -> new: train t_0d20a0df->t_92193f52,
  t_9d3d9f71->t_72c7272c, t_e881d563->t_aee08fa7, t_6e7e8d43->t_fdae60b2; val t_1bd9f5dc->t_b6cd5fd6,
  t_49951597->t_c817cbba, t_d79e4b29->t_fd370f71, t_1c76cb53->t_9257d036, t_fdb64bdd->t_6bf01949,
  t_34197b9c->t_30866f0b, t_7df32265->t_588e07e6, t_c3fa6bb0->t_cdf26223; test t_a24f00b7->t_2a8547b3,
  t_66d69b58->t_78bc442d, t_8cea31bd->t_fff0b2e4, t_062130fe->t_d610b317.
- Checks: test_build + test_score 22 passed; snap oracle 12/12 on the new train and val tasks (live;
  test tasks not run; tests/test_live.py takes FW_LIVE_TASKS). Backup of the previous splits, task map
  and tasks/ in archive/before_glia_swap_2026-11-30/. The 11 unused candidates stay in
  tasks/candidates/ and truth/glia_candidate_map.json.
- Scores recorded before this (both runs) are on the old task set; they are not comparable split-for-split.

## Glia in merge tasks: 4 replaced, 50 merges added (2026-12-04, user request)

- Review: truth/merge_review/ (Spelunker links per merge task, the split monitor's link format; private,
  since links carry root ids and edit points). The user flagged 4 merge tasks as glia: val t_16bafc7e,
  t_28f685a2; test t_b3757d28, t_dde84f6e (data/glia_flagged.json version 2, key `merges`).
- Screen: the merged supervoxels end, at 783, in one root that is a classified neuron
  (hierarchical_neuron_annotations). 3 of the 4 flagged had come apart again by 783 (2 roots); the 4th is
  one classified optic neuron, so no table catches it. 89 of the other 96 pass.
- `build/glia_candidates.py --merges`: the source sampler's draw (seed 42) past every operation used or
  turned down so far; eligible merge, not tagged, passes the screen, clean truth. 64 kept from 15,200 ids
  (9 rejected): 4 replacements, 50 additions (train 26 / val 12 / test 12, user; slots shuffled, seed 42),
  10 spares for rejections in review. Checkpointed in truth/merge_candidates.partial.json (resumes;
  removed when done); run in tmux `merge_draw`. data/merge_candidates.json, truth/<op>.json.
- `--merge-apply`: data/operations_v5.csv (sha256 05f90d3f81ab0eaf; flagged rows swapped, 50 appended) and
  data/splits.json version 5; config_version 7 points at v5; build_states wrote 1050 task files, 0 problems.
  Merges now train 76 / val 37 / test 37 (splits unchanged 50 / 25 / 25). Flagged -> new: val
  t_16bafc7e->t_b222f76b, t_28f685a2->t_7c272bbc; test t_b3757d28->t_0f075d6f, t_dde84f6e->t_ca2d3acb.
  tests/test_build.py expects 250 rows / 150 merges.
- Backup of splits, task map, config and tasks/ in archive/before_merge_swap_2026-12-04/.
- Next: the user reviews the 54 new and replacement merges (truth/merge_review/index.html); rejected ones
  are swapped for the spares in draw order.
- Scores recorded before this are on the old task set (merges only; the split-only run is unaffected).
- Review: the user rejected test t_7df2a7c4 (a new merge); `--merge-reject t_7df2a7c4 --csv-version 6` gave its
  slot to the first spare, now test t_a36dbc52: data/operations_v6.csv (sha256 0055e5be84e93c1a),
  data/splits.json version 6, config_version 8; build_states 1050 files, 0 problems. 9 spares left. Backup in
  archive/before_merge_reject_2026-12-04/. (While making it, the pre-v5 copies of splits.json, task_map.json and
  config.yaml in archive/before_merge_swap_2026-12-04/ were overwritten by mistake; restored: splits and config
  from git HEAD, the task map from the v5 map minus the 54 new plus the 4 flagged entries, checked against the
  v4 splits and the backed-up task files.) The user accepted the other 53.

## Files added beyond PLAN.md Section 9 (for the user to confirm)

`PROGRESS.md`; `__init__.py` files; `outer/config.py` (config loading, CSV hash check, token secret);
`outer/sandbox.def` + `outer/sandbox.sif` (gitignored); `outer/prompts/{TASK.md, meta_create.md,
meta_revise.md}`; `services/tokens.py`; `services/httpserver.py`; `tasks/index.json`;
`truth/task_map.json`; `tests/{conftest.py, fakes.py, harnesses/}`; `.venv/` (gitignored);
`runs/loop_state.json`, `runs/world_requests.jsonl`, `runs/live_oracle_check.json`;
`build/build_negatives.py`, `build/replace_splits.py`, `data/operations_v2.csv`, `truth/negatives/`,
`services/aliases.py`,
`outer/prompts/proofreading_guide.md` (negatives, opaque ids, the guide);
`build/replace_edits.py`, `data/operations_v3.csv`, `truth/negatives/synapse_cache.json`,
`runs/build_negatives.log`, `runs/replace_edits.log` (2026-11-20); `archive/` (2026-11-22); `outer/dashboard_export.py`, `runs/dashboard/` (2026-11-22);
`harnesses_split/`, `runs_split/`, `feedback_split/`, `outer/prompts/split_only/` (approved 2026-11-29);
`build/glia_candidates.py`, `data/glia_flagged.json`, `data/glia_candidates.json`, `tasks/candidates/`,
`truth/glia_candidate_map.json`, `data/operations_v4.csv` (2026-11-30);
`data/merge_candidates.json`, `data/operations_v5.csv`, `data/operations_v6.csv`, `truth/merge_review/`, `truth/merge_candidates.log`, `truth/viewer/` (merge / no-merge viewer: extract.py, template.html, merge_viewer.html; published privately at https://claude.ai/artifact/Mgf2YKJMMQbrTiQDWy1zDS) (2026-12-04).
New config keys: `config_version`, `data.source_path`, `data.sha256_prefix`, `flywire.*`,
explicit cache prices, `limits.parallel_tasks`, `limits.meta_wall_s`, `world.socket`,
`world.max_cutout_voxels`, `world.max_roots_per_call`, `proxy.socket`, `proxy.upstream`,
`proxy.api_key_file`, `secrets.*`, `sandbox.*`, `negatives.*`, `loop.accept_min_gain_pp`,
`loop.evaluate_test_every_round`, `run`, `run_profiles` (2026-11-29).

## Open items for the user

1. Put the Anthropic API key in `~/.config/flywire_harness/anthropic_api_key` (README.md).
2. Approve Phase 5 (`outer.create --yes`, worst case $50), then measure cost per task on 5 train tasks.
3. Set `budget_usd.total` before Phase 6.
4. Confirm the vis-node sandbox (8 parallel containers on della-vis1) is acceptable on a shared node.
