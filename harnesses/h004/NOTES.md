# FlyWire proofreading harness — NOTES

## v4 (round 4) = h000 + large-single-contact veto + h003's multi-contact LLM check
2-segment tasks (contacts = vertices of the bigger mesh within 60 nm of the other, clustered at 1 um):
* 0 contacts: merge at closest vertex pair (gap <= 6 um) — unchanged from h000.
* 1 contact: merge at it, **unless the contact has >= 140 contact vertices → none** (new).
  Train: the 4 no_merge FPs of h000 had 191/159/74/35; every single-contact merge *hit* had <= 121;
  the two single-contact merges with >= 202 were too_far misses anyway (big side-by-side touch, real
  join elsewhere). So this veto cannot lose a hit on train (threshold sits in the 121–159 gap).
  It replaces h003's EM boundary-ratio veto (< 0.77), which lost >= 2 val merges.
* >= 2 contacts: h003's check (iface.py, prompt_membrane.txt): EM boundary ratio on the 10 largest
  clusters; clusters with ratio >= 0.88 (≤ 3) rendered (3 sections, EM | tinted A/B) and judged by
  claude-opus-5-5 (effort low, 3 samples, cached system prompt); merge if mean P(same) >= 0.82.
  Evidence that it is safe: in h003 it made 0 FPs on 200 train and 100 val no_merge tasks.
1-segment tasks: always none (still).

### Measured (score_train request 020320_153c4b: all 250 merge/no_merge train tasks + 6 split/no_split)
| | merge | no_merge | split | no_split | score |
|---|---|---|---|---|---|
| h000 | 28/50 | 196/200 | 0/50 | 200/200 | 63.5% |
| **v4** | **33/50** (12 none, 5 too_far) | **198/200** | 0/50 (none) | 200/200 (none) | **66.25%** |
LLM spend $0.63 for 256 tasks (≈ $0.015 on tasks that reach the LLM), max wall ≈ 80 s.
Val expectation is modest: val merge was already 19/25; the veto should fix ~2 of the 4 val no_merge
FPs (+0.5 pp); the LLM check gained between 0 and 1 val merges in h003 (decomposition unknown).

### Explored this round, dropped (scripts in dev_scripts/, caches in /work/.tmp, not kept)
* **Split size gate**: L2 node count ≥ 2000 → 8/50 split vs 0/200 no_split on train (≥1500: 10 vs 3;
  largest no_split 1914). Firing a split there is nearly free, BUT localization failed:
  - Spectral (Fiedler) sweep cut of the L2 graph (split_big.py, unused): 0/11 on big split tasks,
    **all `sides_not_separated`** → the human edit cuts off a *small* piece elsewhere; the big
    bisection is not the edit (the segments remain multi-error tangles after the edit).
  - Bridge candidates attaching at branch blocks with ≥20-node pieces (split_big.bridge_candidates):
    30–450 per big segment, too many for an LLM to pick one within 2 um. Not attempted.
* "Manual merge edges" (L2 edges between non-adjacent chunks, tolerant to centroids on chunk
  faces): 3/50 split vs 23/200 no_split segments have any; no signal. Approximate-L2 fraction: same
  in split / no_split (~3%). Task timestamps: same month distribution for all kinds (no leak).
* Soma detector by voxelizing the mesh (400 nm, slice hole filling, EDT ≥ 1.6 um): fires on dense
  arbors/glia; 0 detected somas in 89/200 no_split. Unreliable.
* Better LLM render for multi-contact merges (iface.render_pair_v2: 4 spread sections, thin A/B
  outlines instead of tint, 1.8 um crop): on the 39 bright-interface candidates (10 merge, 29
  no_merge) no better separation than v1 (no_merge t_2eb4c7a6 still 0.80 > two true merges at 0.78).
  Kept the v1 render. The judge seems to be at its limit on these images.

### Ideas for next rounds
* Split remains 0. A hit needs the small removed piece's attachment point within 2 um. Possible
  route: per-piece "does this piece belong to the same cell" scoring (glia texture, calibre jump,
  direction) over bridge candidates — but candidate counts are large; need a strong prior first.
* The h002 gap-face rule (+5 train merges, +0 val) is not included; code was not kept.

---
# Earlier notes (h000 / v1)

## v1 design (current)
Deterministic geometry only. **No Claude calls** (cost $0/task), wall time ≤ ~30 s/task.

* `harness.py` — entry point `run(...)`. Any exception → `{"action": "none"}` (never crashes).
* `geom.py` — mesh vertices (deduplicated), contact detection, clustering, closest pair, snapping a
  point to the nearest 16×16×40 voxel of a given root (`world.segmentation` cutout).
* **2-segment tasks**: fetch both meshes; "contact" = vertices of the bigger mesh within 60 nm of the
  smaller mesh; single-linkage cluster contacts at 1 µm.
  * 0 contact clusters → merge at the closest vertex pair (if gap ≤ 6 µm), each point snapped onto its own segment.
  * exactly 1 contact cluster → merge at the cluster center (snapped onto each segment).
  * ≥ 2 clusters → `none`.
  Rationale: no-merge pairs are two proofread neurons that synapse, so they always touch, usually at many
  places (train: 0/200 with no contact, 4/200 with one cluster, median 7 clusters). True merge pairs
  touch at most once in 35/50 train cases (16 have no contact at all: the split crosses a missing /
  misaligned section; gaps were 60–320 nm except two at ~3.8 µm).
* **1-segment tasks**: always `none` (see "split" below).
* `split_heur.py` — L2-graph utilities (graph build, linear-time bridge subtree sizes). Not used by `run`.
* `data/train_labels.txt` — kind of each train task (from an all-`none` score_train run; kinds are reported).
* `dev_scripts/` — exploration scripts (expect /work/tasks, /work/world_tokens.json, write to /work/.tmp).

## Measured (score_train, train set)
| version | merge | no_merge | split | no_split | est. score |
|---|---|---|---|---|---|
| all `none` | 0/50 | 200/200 | 0/50 | 200/200 | 50% |
| contact rule, 1-cluster only if < 25 contact pts | 23/50 | 200/200 | 0 | (none) | 61.5% |
| **v1: 1-cluster any size** | 28/50 (7 too_far) | 196/200 | 0/50 | 200/200 (none) | **63.5%** |
(no_split verified on 15 tasks in the final run; always `none` by construction.)

Two-cluster rule would be bad: ncl==2 is 4 merges vs 16 no_merge; a merge guess is worth it only if
P(merge)·P(location right)·4 > P(no_merge) (per-kind weighting: 50 merges vs 200 no_merges).

## What I tried that did not work
* **Contact "endness"** (does a segment end at the contact? mesh-vertex offset / asymmetry within
  1–4 µm): mild shift for true merge sites (13 positives found by trying top-k clusters) vs 1669
  no-merge contacts; not separable enough to gate multi-contact pairs. Among 22 multi-contact merges the
  true site was the 1st/2nd/3rd largest contact cluster in 7/4/2 cases.
* **Split location**: most balanced L2 bridge → 2/50 hits. Extreme-to-extreme L2 pair is on opposite
  sides of the true cut in 7/16 (so the removed piece often contains an extremity), but where the cut is
  along that path is unknown.
* **Split detection**: split segments are larger (median 564 L2 nodes vs 186 for no_split) and slightly
  leafier; cycles/degree stats do not differ. Soma detector (L2 centroid distance to mesh surface > 2 µm)
  finds almost no somas (2/50 split, 3/200 no_split) — not useful.
* A split guess on a no_split task costs 1/4 of what a split hit gains, so a split rule needs >~20–25%
  location-correct precision among the tasks it fires on. Nothing reached that.
* Deliberately NOT done: using the `sides_not_separated` vs `too_far` miss reasons to binary-search true
  cut locations on train (would reconstruct the location signal that task v4 removed).

## Ideas for next versions
* Merge, multi-contact pairs (22/50 merges missed): a learned/LLM judgment per contact cluster with EM +
  mask views. Literature (guide) says LLMs are near chance on fly merge judgments, and with 200
  no-merges × ~7 clusters, per-cluster specificity must be ~99% to pay. Try only with worked examples
  and measure precision first.
* Gap merges > 2 µm (2 misses): points at the closest pair are each ~1.9 µm from the gap midpoint.
* Split: candidate generation (X-crossings, perpendicular branches, twig-to-twig junctions) on a mesh
  skeleton, then LLM multiple choice with EM views; gate with segment size.
