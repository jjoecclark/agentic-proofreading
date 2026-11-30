# FlyWire proofreading harness — NOTES

## v2 (round 2) — changes over v1 (h000)
Still deterministic, no Claude calls ($0/task). One addition to 2-segment tasks (`gapface.py`):

1. **Gap-face merge rule (runs first).** Near-contacts = vertices of one mesh within 300 nm of the
   other, clustered at 1 µm (≤ 30 clusters, 4 threads). For each, a 2×2×1.2 µm segmentation cutout:
   if no z-section holds both A and B, and A's last section and B's first section facing each other
   overlap in xy with IoU ≥ 0.1, the two are the cut faces of one neurite broken across missing /
   unsegmented sections → merge, one point on each face (best = largest overlap·IoU).
   Train evidence: 16/50 merges have such a face (IoU 0.11–0.97, almost all across 2–4 fully blank
   segmentation sections, e.g. z-sections 2176–2177 recur in 7 tasks); 15/200 no_merge pairs have a
   z-gap-separated near-contact but **all with IoU = 0** (offset ≥ 200 nm, tiny faces). Fixes 3
   `too_far` merges (single tiny touch chosen while the real join was a gap nearby) and 2 multi-contact
   merges (t_1e8b41c4, t_e730f44e).
2. (Tried, **removed**) single-contact side-by-side veto: z-separability of A vs B in a box at the
   single contact; `none` if sep < 0.65 and A, B share >= 25/31 sections. At the 300 nm-cluster center
   it separated all 4 v1 no_merge FPs (0.58–0.64) from the single-contact merges (>= 0.66), but at the
   60 nm-cluster center (what the harness uses) two FPs moved to 0.71/0.86 → only 2/4 caught, margin
   0.60 vs 0.66. Too location-sensitive; a lost merge costs 4× a gained no_merge. Function kept in
   `gapface.z_separability` (unused).

### Measured (score_train, train, v2)
| | merge | no_merge | split | no_split | score |
|---|---|---|---|---|---|
| v1 (h000) | 28/50 | 196/200 | 0/50 | 200/200 | 63.5% |
| **v2** | **33/50** | 196/200 | 0/50 | 200/200 (unchanged code path) | **66.0%** |
merge/no_merge: full 250-task run (with the veto: 198/200 no_merge; veto then removed and the 4
affected no_merge tasks re-run → misses as in v1). Wall time ≤ 160 s/task (median ~15 s), $0.
Remaining merge misses: 12 multi-contact `none`, 2 gaps of ~3.8 µm (too_far), 2 big-contact too_far.

Explored and dropped this round:
* Generalized face detector (any section pair, incl. adjacent sections = misalignment, d=1): adjacent-
  section "faces" occur as often in no_merge contacts (13/127 with ratio > 0.2) as in merges — useless.
  Blank-section faces found nothing beyond rule 1.
* Split tasks at missing sections: scanned blank sections along the segment (16 nm seg columns through
  the z-range; coarse seg/sv levels ≥ 32 nm and EM ≥ 32 nm return HTTP 500 OutOfBounds on this server)
  and checked footprint continuity at each crossing. Only 3/8 split vs 1/18 no_split even had a
  crossing; most split segments cross no blank section. Not a general split locator.
* World API latency: ~1–7 s per cutout regardless of size (latency-bound); a tall 21×21×1000 column
  costs the same as a small box.

## v1 design (base of v2; v2 adds the gap-face rule in front of it)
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

## Ideas for round 3
* Val merge was already 19/25 for v1, so the gap-face gain on val may be smaller than on train
  (+5/50). The big untouched pools are still split (0/50) and the 12 multi-contact merges.
* Split: a missing-section scan does not explain most splits. Next would be candidate junctions on the
  L2 graph and an LLM multiple choice over rendered views, gated by size (all train split segments
  have >= 251 L2 nodes, vs about 35% of no_split). Break-even needs > ~20% of fired tasks to hit.
* dev_scripts/zsep.py, face.py, face2.py, splitgap.py: this round's exploration (cache under /work/.tmp).
