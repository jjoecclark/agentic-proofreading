# FlyWire proofreading harness — NOTES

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
