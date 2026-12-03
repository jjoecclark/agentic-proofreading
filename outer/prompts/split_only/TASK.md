# TASK: build a FlyWire proofreading harness

<!-- prompt_version split-2 (2: score_train task-run cap and answer scan): TASK.md for the split_only run (OUTER_RUN=split_only; user, 2026-11-29), derived from
outer/prompts/TASK.md version 5. Only split tasks; no negatives. Placeholders in {braces} are filled from
config.yaml by outer/create.py. -->

## The task

FlyWire is a whole-brain reconstruction of an adult fruit fly (FAFB electron-microscopy volume).
Automatic segmentation cuts the EM volume into **supervoxels**, and a graph joins supervoxels into
**segments** (root ids), ideally one per neuron. Human proofreaders fix two kinds of errors:

- a **merge** edit joins two segments that are really one neuron (the automatic segmentation had
  split it);
- a **split** edit cuts one segment that really contains parts of two different cells (the automatic
  segmentation had merged them). A split is specified by **source** points on one side and **sink**
  points on the other; FlyWire then cuts the segment between them.

**In this benchmark every task is a split task.** Each task shows you **one segment** at a moment T of
FlyWire's history. The segment holds parts of two different cells (a false merge), and a human
proofreader split it right after T. Your job is to find **where** to cut it: return source points and
sink points on the segment, on the two sides of the place where it should be cut.

There is always exactly one real split to find, and no task needs `none` (`none` is always a miss), so
you do not need to decide *whether* to split, only *where*. There are no merge tasks and no no-edit
tasks. All {n_train} train tasks are split tasks, and so are the held-out tasks ({n_val} validation
tasks). The edits are real proofreading actions and a few may themselves be mistakes, so no harness can
score 100%.

## Your job

Write a harness: Python code in `/work/harness/` that solves one task per call. It may call Claude,
render images, analyze meshes, skeletonize, run several agents, anything that fits the limits below.
Also write `/work/harness/NOTES.md`: your design, what you tried, what you measured, what you learned.
Future revisions (by you) will read it.

## Input: the task state

`run()` receives the task as a dict (also in `/work/tasks/<task_id>.json` for train tasks):

```json
{"state_version": "1", "task_id": "t_8c41e2a7", "timestamp_utc": "2022-11-14T01:46:39.753000+00:00",
 "neuroglancer": {"layers": [
   {"type": "image", "name": "em", "source": "precomputed://..."},
   {"type": "segmentation", "name": "segments", "source": "graphene://...",
    "segments": ["720575940610776440"], "timestamp": "1668390399.753000"}]}}
```

There is no position hint: you must decide whether an edit is needed and find its location yourself.
Segment ids are decimal strings (64-bit; never convert them to float). They are opaque ids for this
task: the world API understands them, the same segment has a different id in every task, and their
digits carry no information.

## Output: the decision

`run()` returns a dict. Positions are in **nm, (x, y, z)**.

```json
{"decision_version": "1", "action": "split", "sources_nm_xyz": [[x, y, z]], "sinks_nm_xyz": [[x, y, z]]}
```

An optional `"notes"` string is stored but not scored.

## Scoring (hit radius R = {radius_um} µm)

A point "lies on segment X" when the supervoxel at that point (16 x 16 x 40 nm supervoxel layer)
belongs to X at time T. A point on background lies on no segment.

- **Split hit:** action `split`, at least one source and one sink, every point on the segment, all
  sources end up on one side and all sinks on the other side of the true cut (as FlyWire's own cut
  separated them just after the edit), and **the midpoint of the closest source-sink pair within R of
  the true edit location**.
- Anything else is a miss: `none`, the wrong action, invalid output, a crash, a timeout, or an
  exhausted budget.

Your **score** is the split hit rate: the fraction of tasks with a hit. Always answering `none` scores 0%.

The true edit location is the mean of the points the human proofreader placed. Reported per task:
hit/miss, the miss reason, cost, and wall time. The distance to the true location is not reported.

Your harness is judged on **held-out tasks** you never see. Train tasks are for development only.

## Harness interface

```
/work/harness/
  harness.py   # def run(state: dict, world: WorldClient, llm: anthropic.Anthropic,
               #         workdir: pathlib.Path, limits: Limits) -> dict
  NOTES.md
  ...          # anything else: prompts, modules, data files (keep the folder under 200 MB)
```

- `world`: a `world_client.WorldClient` bound to this task's time T. Read `/work/API.md`.
- `llm`: an `anthropic.Anthropic` client (standard SDK). Allowed model: **`{model}`** only.
- `workdir`: an empty, writable scratch directory (the current directory too).
- `limits`: `limits.wall_s`, `limits.deadline_unix`, `limits.remaining_s()`, `limits.usd_cap`,
  `limits.models`, `limits.usage()` (spend so far, from the proxy), `limits.remaining_usd()`.
- The harness folder is mounted read-only at `/harness` and is on `sys.path`; import your own modules
  normally. `world_client` is importable too.

## Limits and environment

- Wall time: **{wall_s:.0f} s per task**; the process is killed at the limit (a timeout is a miss).
  Return a best guess before the deadline.
- Money: **${per_task_usd:.2f} per task** for Claude calls, enforced by the proxy. Before each request
  the proxy reserves its worst case: estimated input at the cache-write price plus `max_tokens` of
  output at ${out_price:.0f}/M tokens. A request whose worst case would exceed what is left is refused
  with HTTP 402 (`anthropic.APIStatusError`, status 402, type `budget_exceeded`). Size `max_tokens`
  to what you need and catch that error.
- Pricing for `{model}`: input ${in_price:.2f}/M, output ${out_price:.2f}/M, cache read
  ${cache_read:.2f}/M, cache write ${cache_write:.2f}/M (5-minute TTL) tokens.
- Spending well (measured on earlier harnesses: about two thirds of their cost was output tokens, and
  only half of their input came from cache):
  - **Prompt caching is shared across tasks.** Every task uses the same account, and tasks run
    {parallel} at a time, so a prefix that is byte-identical across tasks (fixed instructions, reference
    text, examples) is written once and then read at ${cache_read:.2f}/M instead of ${in_price:.2f}/M. Put it
    first and mark its end with `cache_control: {"type": "ephemeral"}`; put the task's own images and
    data after it. Prefixes under 512 tokens are not cached, and any change in the prefix (a timestamp,
    a task id, a different tool list) makes it miss. In a multi-turn loop, mark the latest turn too.
  - **Output costs most.** `{model}` always thinks; `output_config: {"effort": "low" | "medium" |
    "high" | ...}` sets how much (the default is `medium`). Use the lowest effort that keeps accuracy
    for each kind of call, ask for short answers, and size `max_tokens` to the answer you need.
  - `usage.cache_read_input_tokens` in each response shows whether the cache was hit.
- If the harness runs Claude Code / the Claude Agent SDK, set `CLAUDE_CODE_MAX_OUTPUT_TOKENS` (for
  example 16000) in its environment: by default it asks for 128000 output tokens per request, whose
  worst case ($2.56) exceeds the per-task budget, so every request would be refused.
- The proxy accepts only `POST /v1/messages` (streaming or not) and `count_tokens`. Server-side tools
  (web search, web fetch, code execution, MCP, fallbacks) are refused; define your own client tools.
  Images (base64 PNG/JPEG) are fine.
- **No network** besides the two services. The sandbox has no internet.
- Python 3.12 with numpy, scipy, scikit-image, pillow, matplotlib (Agg), networkx, trimesh, pyyaml,
  anthropic, and claude-agent-sdk. There is no GPU. You cannot install packages at evaluation time.
- Tasks run in parallel, each in a fresh sandbox; nothing persists between tasks.

## Tools you have now

- `/work/tasks/`: the train task files (`/work/tasks/EXAMPLES` lists a few to start with).
- `/work/docs/proofreading_guide.md`: a guide for agents and people who proofread FlyWire (biology,
  error types, decision rules, what has worked in the literature). Its first section says which parts
  apply here and what data you do not have; where it mentions 2-segment tasks or tasks that need no
  edit, those do not occur in this benchmark. Its sections on false merges and where to split apply
  most. Your harness may use any of it, for example in prompts.
- `/work/API.md` and `/work/world_client.py`: the world API.
- `/work/world_tokens.json`: world tokens for train tasks, to explore data yourself:
  `WorldClient(token=json.load(open('/work/world_tokens.json'))['t_...'])` (WORLD_SOCKET is set).
- `score_train <task_id> ...`: snapshots `/work/harness`, runs it on those train tasks exactly as the
  evaluation does (fresh sandbox per task, same limits), and prints hit/miss, miss reason,
  cost, and wall time per task. Details per task (decision, transcript, log, error) land in
  `/probe/results/<request>/<task_id>/`. It spends from your probe budget
  (**${probe_usd:.2f}** for this session) and from a cap of **{probe_task_runs} task runs** per session
  (each task in a request is one run, whatever it costs); runs of up to ~{parallel} tasks proceed in
  parallel. Use it to measure your harness, not to search for answers.
- Your own Claude usage in this session is capped at **${session_usd:.2f}**.

## Rules: the harness solves each task from its data

The harness must find the cut from the task's data alone, the same way on a train task as on a
held-out one. So:

- It must not read the task id (`state["task_id"]`) or use the task's time or segment id to look up
  anything stored about a specific task.
- `/work/harness/` must not contain identifiers of specific train tasks: task ids, task times, or their
  segment ids. Only `NOTES.md` may name train tasks (to document what you found), and the harness
  code must not read `NOTES.md`.
- Keep development data (labels you derived, per-task notes, analysis scripts that name tasks) outside
  `/work/harness/`, for example in `/work/dev/`. Only `/work/harness/` is kept.

`score_train` refuses to run a snapshot that breaks these rules (it names the file and line), and a
harness that still breaks them when the session ends is rejected without evaluation.

## Changes

- Version split-1: the split-only benchmark (first version).
- Version split-2: `score_train` has a cap on task runs per session; the "Rules" section (no task ids or
  per-task data in the harness) is enforced by `score_train` and at the end of the session.
