# FlyWire proofreading harness — NOTES

## v3 (round 3) — changes over h000 (v1)
New: **EM membrane evidence at contacts** (`iface.py`) + a cheap Claude check. The h002 gap-face rule
(train +5 merges, val +0) is NOT included.

Physics: two different cells touch across a membrane, so the EM under the A|B segmentation boundary
is dark. A neuron the segmentation cut in two usually has no membrane at the cut: the boundary runs
through bright cytoplasm. Feature `boundary_ratio` = mean EM (16 nm) of in-plane A|B boundary voxels /
mean EM of all A and B voxels in a 2x2x0.8 um box at the contact cluster center (EM==0 excluded).
* no_merge contacts (1340, all clusters of 200 pairs): median 0.72, 95th pct 0.83, 99th 0.93.
* contacts at known true merge sites (12 single-contact h000 hits): 0.79–1.05, median ~0.87.
* single-contact h000 misses (too_far) had 0.66–0.80: the contact is a real cell-cell touch and the
  join is elsewhere, which fits the physics.

Rules (2-segment tasks):
1. 1 contact cluster: **veto** (none) if ratio < 0.77. The 4 no_merge single-contact pairs: 0.70, 0.70,
   0.75, 0.75 (these were all of h000's no_merge false positives); merge hits ≥ 0.79. Thin margin.
2. ≥2 clusters (was always none): ratio on the 10 largest clusters; clusters with ratio ≥ 0.88 (≤3, by
   ratio) are rendered (3 sections with most A|B adjacency; raw EM 8 nm | EM tinted A red / B blue,
   1.4 um crops, 2x upscaled) and shown to claude-opus-5-5 (effort low, prompt `prompt_membrane.txt`,
   cached system prompt, 3 samples). Merge at the cluster center if mean same_cell_probability ≥ 0.82.
   The ratio alone was not enough: ratio ≥ 0.95 fires on ~8/196 multi-contact no_merge pairs.
   The LLM (3 samples, low effort): multi-contact merges 0.95, 0.93, 0.85, 0.83, 0.83 (all 5 became
   hits) vs no_merge max 0.80 (3 at 0.80, 2 at 0.75; others ≤ 0.4). **Margin is thin (0.80 vs 0.83)**;
   the LLM answers are quantized (0.75/0.8/0.85). Medium effort did not separate better.
   Images where the LLM said "same cell" on no_merge pairs really do show a membrane-less A|B cut
   (segmentation quirks in proofread cells), so the image cannot do much better.
3. 0 contacts: unchanged.
Cost ≈ $0.005 per LLM call (≈1000 input tokens incl. image, ~30 output); ≤ $0.04/task, wall ≤ 30 s.

### Measured (score_train, all 250 two-segment train tasks, request 003625_c14a72)
| | merge | no_merge | split | no_split | score |
|---|---|---|---|---|---|
| h000 | 28/50 | 196/200 | 0/50 | 200/200 | 63.5% |
| **v3** | **33/50** (14 none, 3 too_far) | **200/200** | 0/50 (unchanged) | 200/200 (unchanged) | **66.5%** |
Total LLM spend for the 250 tasks: $0.64.

### Explored this round, dropped
* Split detection by mesh "X-crossings" (4 arms in a 1.5–2.5 um shell, two collinear pairs): rate per
  sampled site is the same in split and no_split segments (~0.3–1%). Useless.
* Split by dark supervoxel interfaces inside a segment (same physics as above): in no_split neurons
  many intracellular SV|SV interfaces are dark (5th pct ratio 0.80; mitochondria, internal membranes),
  so no localization. Also: `supervoxels()` returns HTTP 500 OutOfBounds for x < 262144 nm
  (16384 vx); `segmentation()` works there.
* L2 degree / glia-likeness, approximate-L2 fraction: no split vs no_split difference beyond size.

### Ideas for next round
* Multi-contact merges still missed: 10 (ratio < 0.88 or LLM said membrane). Better renders (more
  sections, 5 rows; or interface-centred crops) might move the LLM; measure no_merge FPs first.
* The membrane ratio might also rank gap/too_far cases. Splits remain 0: need a candidate generator
  with location prior; nothing found.
* dev_scripts/iface2.py (features for all contacts → /work/.tmp/iface2_*.json), an3.py (thresholds),
  render_ab.py + llmtest.py (LLM calibration), runlocal.py (run harness locally).

---
# Earlier notes (h000 / v1)

## v1 design (base of v3)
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
