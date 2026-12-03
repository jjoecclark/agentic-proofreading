# FlyWire split harness — notes (h005 candidate = v11, round 5; started from h004/v10)

## Round 5 (v11): what changed and why
Started from h004 (current best: 5/50 train, 5/25 val), the best measured pipeline. Diagnosis from its
train feedback: **the local judge had a strong position bias.** Each of its 3 samples saw the identical
(cached) prompt with the candidates in the same order, and whenever it overrode the consensus
unanimously it picked the LAST candidate shown: 22 of 22 switches (15/15 with 2 candidates, 7/7
with 3). Switched tasks hit 1/22 (3/22 bracketed); kept tasks 4/28 (5/28 bracketed). The last
candidate is usually a step-1 *alternative* hypothesis, so the judge was in effect "prefer the
alternative", not a judgement of the evidence. Changes (all in `pathmode.py`):
1. **Debiased judge** (`_judge`, `_judge_orders`). Each of the `N_JUDGE=3` samples sees the candidates
   in a different order (cyclic rotations, letters assigned by display position, close-ups re-rendered
   with that letter). The votes are mapped back to candidate indices, and the primary (consensus)
   candidate is replaced only when all 3 samples pick the same other candidate. The samples no longer
   share a prompt cache (they differ), which costs about $0.02 more per task.
2. **`N_HYP` 3 -> 5**: every distinct step-1 hypothesis (the 3 samples' best answers plus their
   alternatives, deduplicated at 6 um) is localised, up to 5. On tasks with a known cut, the truth was
   usually NOT the consensus candidate (2 of 7), so recall over hypotheses matters.
3. **`CAND_MERGE_NM` 3 -> 5 um**: localised cuts closer than 5 um count as one candidate. Before, two
   near-duplicates of the true junction could split the judge's votes (seen on t_a40158c1).
Cost ~$0.50/task (h004 $0.45), wall 70-260 s.

### Measured
- **Offline judge test** (dev scripts in /work/dev, not kept): candidates from the full pipeline were
  pickled for the 8 train tasks whose cut is known within ~2-4 um (h004 hits and too_far:
  t_028595c7, t_0d3d50b8, t_6497c338, t_6e7e8d43, t_3e4ba717, t_a40158c1, t_fac071b2, t_724e8afd),
  then each judge ran on the same candidates.
  | candidates | h004 judge | v11 judge |
  |---|---|---|
  | N_HYP=3 (7 tasks with >1 candidate) | 5/7 right | **6/7** right |
  | N_HYP=5 (6 tasks with the truth among >1 candidates) | (picks last; would miss 2 of 3 three-way tasks) | 5/6 right; the miss was the vote split fixed by item 3 |
  Two repeat runs of the v11 judge on identical candidates gave identical picks, so the judge is
  deterministic given the images. Its run-to-run variance comes from the candidates themselves (slightly
  different positions, so different close-ups): on t_0d3d50b8 it kept the right candidate offline but
  switched away in a score_train run. With the h004-style candidates, the consensus alone was right on
  only 2 of 7.
  Caveat: this set is biased (cuts an earlier harness found).
- **score_train (v11, 31 tasks, one run each)**: 12 tasks (h004 switched there) gave **0 hits** (h004 1
  hit + 2 too_far on them). 19 other tasks gave **1 hit (t_95e14e3c, via a correct debiased switch) +
  4 too_far** (h004 2 hits + 1 too_far). Bracketed: v11 5/31, h004 6/31; hits 1/31 vs 3/31. Within
  run-to-run noise (step 1 alone moves 2+ hits per 25 tasks), so this is not a demonstrated gain on
  train. A further 8-task run hit the probe budget mid-flight (HTTP 402 on several calls) and is not
  counted: 0/8, including t_0d3d50b8, where the judge switched to the wrong candidate.
- Probe budget used: all $20, 51 task runs.

### Learned
- **too_far is now a big share of the bracketed results** (v11: 4 of 5; h004: 3 of 8). Our two points
  are ~3-4 um apart around the chosen cut, so the proofreader's mean point lies >2 um from a cut we
  did bracket. t_724e8afd (two fused somata) is too_far in every round. Without the true points there
  is no data to model where proofreaders put their points; a later round could try placing the pair
  across the contact (end-on-side merges) rather than along the path.
- In the judge's wrong picks seen in the images (t_3e4ba717), it called a thick neurite ending
  abruptly on the side of a thinner one a "side branch", and preferred a parallel-contact candidate.
  A calibre rule (a branch is not thicker than the neurite it leaves) might help. Not tried: it rests
  on one example.
- Step 1 and the localisation chain stay the main noise source. With 3 samples per step, positions
  still move by 2-10 um between runs (t_6497c338: 7 um off in v11, a hit in h004; t_fac071b2: 2 um off).

### Ideas for next rounds
- Budget the probe: ~$0.5/task means ~38 task runs per round. Use the offline candidate cache
  (pickle the judge's candidates, rerun only the judge) for judge work, as done here.
- Localisation precision: a final +-2.5 um step at 0.25 um labels on the chosen candidate only.
- More step-1 diversity (a 4th/5th sample with oblique views) for candidate recall.

---

# FlyWire split harness — notes (h004 candidate = v10, round 4; started from h003/v9)

## Round 4 (v10): what changed and why
Started from h003 (current best: 4/50 train, 4/25 val) because its pipeline is the best measured. In
its logs the 3 step-1 samples usually agree but are often wrong together, and across runs step 1 varies
a lot. Measured on the 9 train tasks whose cut location I know from earlier hits / too_far results, the
consensus hypothesis landed within 3 um of the known cut in only 3-7 of 9 tasks per run. In 6-9 of 9,
some hypothesis that Claude had produced got there. So the loss is in *choosing* among hypotheses, and
v10 adds a selection step:
1. **Step 1 also asks for a second-best hypothesis** (`alt_foreign_point`, `alt_main_point`,
   `alt_merge_point`, a genuinely different answer). `_hypotheses` keeps up to `N_HYP=3` distinct
   hypotheses (merge estimates >6 um apart): the consensus first, then the other samples' answers,
   then the alternatives. Each follow-up gets a text line saying which hypothesis (F, M, X) it follows.
2. **Every hypothesis is localised in parallel** with the unchanged h003 chain (2g -> 2.5g -> 3g). The
   primary (consensus) chain keeps h003's 3 samples per step; the alternatives use 1 sample per step.
   Candidate cuts closer than 3 um are merged. `shade.render`/`render.projection` now take a global
   lock because pyplot is not thread-safe.
3. **Local judge** (`_judge`, `P_JUDGE_LOCAL`, `JUDGE_LOCAL=True`). For each candidate it shows 3
   close-ups (+-5 um): a top view with the part that is cut away in orange and the part that stays in
   blue, the same top view coloured by depth, and a front view coloured by side. Claude judges only
   the local evidence (a neurite end fused onto another neurite, a crossing or contact, a bridge, a
   calibre jump, glia, as opposed to a normal smooth fork). 3 samples. **It switches away from the
   primary only when all 3 votes agree on the same other candidate.**
Cost ~$0.45/task (h003: $0.23), wall time 60-370 s.

### Measured
- **score_train, all 50 train tasks, with an earlier judge** (the "global" `P_JUDGE`: whole-segment
  two-colour split previews plus a +-8 um zoom, majority vote, all hypotheses localised with 1
  sample): set A (first 25) **4/25** (t_0d3d50b8, t_67920d82, t_7b681125, t_93c3dd16; too_far
  t_3e4ba717, t_724e8afd), set B **0/25**. Total 4/50, the same as h003's 4/50. The probe budget ran out
  during set B: 9 of its tasks had some Claude calls refused (HTTP 402) and fell back. When the judge
  overrode the consensus, the cut was bracketed 2 times in 18; when it kept it, 4 times in 29. The
  global judge reasons about whole-piece plausibility, as step 1 does, so it adds little.
- **Local evaluation of the final design (dev/run_local.py, my own budget, no score_train budget
  left).** On the 9 train tasks with a known cut (within ~2 um: t_0d3d50b8, t_6e7e8d43, t_7b681125,
  t_f230a32a, t_67920d82, t_93c3dd16, t_724e8afd, t_b8300b29, t_3e4ba717), a run counts as good
  when the final cut lands within 3 um of it. Totals over 3 runs (27 task-runs):
  | rule | good |
  |---|---|
  | primary (consensus) only = h003 behaviour | 12/27 |
  | local judge, unanimous switch (shipped) | **15/27** |
  | local judge, majority switch | 15/27 |
  | oracle (best candidate) | 22/27 |
  Unanimous switches went right 6 times (t_6e7e8d43 3x, t_7b681125, t_f230a32a, t_724e8afd) and wrong 3
  times (all t_0d3d50b8, where the judge always prefers a far candidate). The global judge, run once on
  the same 9 tasks, switched right once and wrong once. **Caveat:** this set is biased (cuts that
  earlier harnesses found) and small. It measures whether the judge picks the right one of the
  candidates, not whether step 1 improved. The 50-task score_train figure is for the earlier global
  judge, not the shipped local one.

### Learned
- Hits seen in split-preview images (t_93c3dd16, t_7b681125): the merge is the END of a thin neurite
  fused onto the side of another neurite (tip contact). The local judge prompt says so.
- Step 1 varies a lot between runs on the same task: the consensus is right on 3 to 7 of the 9
  known tasks per run. Run-to-run noise on a 25-task probe is therefore about 2 hits.
- Size prior is NOT supported: hits include cuts that remove only 7-11% of the surface (t_0d3d50b8,
  t_93c3dd16), so do not add a "balanced pieces" rule.
- score_train budget: two 25-task runs at ~$0.40/task used the whole $20. Next round: probe on 12-15
  task subsets, or run with `N_HYP=2` while developing.

### Ideas for next rounds
- The oracle gap (22 vs 15 of 27) is in selection: give the local judge an EM slice (8 nm) through each
  candidate contact with the mask outline, or several depth slabs, so it can tell a contact from a fork.
- More hypothesis diversity (e.g. 4 step-1 samples, one of them with oblique views), because the
  right cut is often only among the alternatives.

---

# FlyWire split harness — notes (h003 candidate = v9, round 3; started from h002/v8)

## Round 3 (v9): what changed and why
Started from h002 (current best: 2/50 train, 3/25 val), because its pipeline (step 1 F/M/X ->
true-connectivity mesh path -> attachment colouring -> zoom) was sound, but the images Claude saw were
matplotlib scatter plots of mesh vertices. In the zooms these come out as sparse dots in which nothing
can be judged: no occlusion, no outlines, no surface (see h002 transcripts). Changes:
1. **`shade.py`: shaded, z-buffered mesh renderer** (neuroglancer-like). Triangles are rasterised by
   sampling points on them (density ~ pixel area), with a z-buffer, Lambert shading, and dark outlines at
   depth jumps and object edges, so a neurite passing in front of another is visibly separate. Fixes: a
   median-depth outlier filter removes back-surface pixels that show through sampling gaps (speckle),
   and small holes are filled. In coarse views (<12 px/um) object outlines are off and thin neurites are
   thickened by 1 px so their colour stays readable. ~1 s per 900 px view. Vertex colours (depth or
   attachment position) are mapped from the deduplicated mesh graph to the raw mesh through
   `MeshGraph.inv`. Every image of the main path (step 1, 2g, 2.5g, 3g) now uses it. `render.py` is only
   the fallback when faces are missing.
2. **New mid-zoom step 2.5g** (`P_STEP25G`, +-20 um, labels every 1-2 um, 3 attachment views + 1 depth
   view). It runs only when the whole-path label spacing is >3 um (paths >90 um). Before, a coarse pick
   off by >7 um could not be recovered by the +-7 um zoom.
3. Fine step 3g: +-6 um, labels every 0.5 um, effort `low`.
4. **Prompt caching across samples**: the 3 samples of each step share identical content, so the first
   runs alone with `cache_control` on its last block and the other two read the cache in parallel.
   Together with item 3 this keeps cost at ~$0.23/task despite the extra step, against $0.39 without it
   (measured on 4 tasks).
5. SYSTEM prompt "How the images work" rewritten for shaded surfaces.

### Measured (score_train, all 50 train tasks, one run each)
| harness | hits | too_far | sides_not_separated | $/task | wall |
|---|---|---|---|---|---|
| h002 (official feedback) | 2 | 2 | 46 | 0.21 | 43 s |
| v9 set A (first 25 alphabetical) | 4 (t_0d3d50b8, t_6e7e8d43, t_7b681125, t_93c3dd16) | 2 | 19 | 0.23 | 60-206 s |
| v9 set B (last 25) | 2 (t_cb05b5b6, t_f230a32a) | 1 | 22 | 0.24 | 55-125 s |
| **v9 total** | **6/50 = 12%** | 3 | 41 | 0.23 | ~90 s |
The cut was bracketed (hit or too_far) 9 times, against 4 for h002. h002's hits on set A (t_7b681125,
t_93c3dd16) are still hits. Set B went from 0 to 2 hits. An early 4-task probe, made before the
coarse-view fix (item 1, thin-neurite thickening) and the caching, got 0/4. Its step-1 picks changed a
lot from h002 (t_0d20a0df, t_3e4ba717), so step 1 stays very sensitive to how the overview is drawn.

### Observations
- Looking myself at a known bracketed cut (t_3e4ba717) in the shaded zoom: the merge (one neurite's
  tip touching another neurite) is obvious, while in the old scatter zoom it could not be seen. The
  views now show the information; the remaining errors are mostly in step 1 (wrong F/M), whose 3
  samples now sometimes disagree.
- EM fetches are slow (8 nm, 6x6 um x 21 sections: 12 s), and the segmentation of a 10 um box at 32 nm
  can exceed the 100k-supervoxel limit. Scanning EM along a 100-400 um path is not affordable. Fetching
  supervoxels alone is fast (~0.6 s).
- Probe budget used this round: ~$13.2 of $20, 54 of 250 runs.

### Ideas for next rounds
- Step 1 is now the bottleneck: try several F/M hypotheses (from different samples) and let a later
  step that sees the shaded attachment colouring choose among them, or render step 1 from oblique
  views as well.
- too_far (3/50): the proofreader's mean point is >2 um from our pair's midpoint even though the pair
  brackets the cut; for an end-touching-neurite merge, placing the pair across the contact instead of
  along the path may match better.

---

# FlyWire split harness — notes (h002 candidate = v8, round 2; started from h001/v7)

## Round 2 (v8): what changed and why
Started from h001 (current best, and the only harness with a validation hit). Its notes and the
feedback said the bottleneck is choosing WHERE on the F->M path to cut (paths are 50-400 um; h001's
step 2 only saw +-15 um around step 1's rough merge guess, so a bad guess could not be recovered).
Changes (step 1 unchanged):
1. **`meshpath.py`: true-connectivity mesh graph.** Mesh vertices deduplicated (8 nm rounding), face
   edges, the few disconnected mesh pieces (chunk seams) linked to the main piece by nearest vertex
   pair. Shortest F->M path on it (scipy dijkstra) replaces the voxel-skeleton path in path mode; the
   old skeleton path stays as a fallback. Build 0.2-15 s.
   Check before building it: the voxel-skeleton path (400-900 nm voxels, closed + hole-filled) stays
   within 2 um of the mesh path almost everywhere (0-19% of nodes >2 um off on 4 tasks), so this
   alone was not expected to fix much; it is needed for item 2.
2. **Attachment colouring (new step 2, `P_STEP2G`).** Multi-source geodesic distance from the path
   gives, for every vertex, the path position where its part of the segment hangs off. The whole
   segment is drawn in 3 projections coloured by that position (turbo, um from F), with numbered
   labels every max(2 um, L/30) along the WHOLE path. Claude picks the label where the path leaves the
   foreign cell (3 samples, median). This is a continuous "multicut preview" of every cut on the path at once.
3. **New step 3 (`P_STEP3G`)**: +-7 um zoom, labels every 0.6 um, 3 attachment-coloured projections
   (colour range = cut +-12 um) + 1 depth-coloured top view; 3 samples, median.
4. `render.projection` takes `cvals/clabel/vmin/vmax` for arbitrary colouring.
Source/sink are still path points at +-2 um, snapped onto the segment. Cost ~$0.21/task, wall 35-140 s.

### Measured (score_train, all 50 train tasks, one run)
| harness | hits | too_far | sides_not_separated |
|---|---|---|---|
| h001 (official feedback) | 1 | 4 | 45 |
| v8 | **2** (t_028595c7, t_7b681125) | 0 | 48 |
Same level within noise (h001-type runs have scored 1-3/50). Not a demonstrated gain. I submit it because
it lets Claude see the whole path and every possible cut on it at once, which the logs show it uses
sensibly, and train did not drop.

### Diagnostics this round (in /work/dev, not in the harness)
- **The 3 parallel samples almost always agree** (step 2g and 3g spreads are usually 0 um). The errors are
  systematic (wrong parts or wrong junction given the same images), so more samples of the same
  prompt add nothing. Diversity has to come from different evidence or views.
- **EM at 16 nm fails for x < ~262 um** (the server checks the box against the 4 nm level bounds, so the
  16 nm voxel index has to exceed 16384). **Use 8 nm EM**, which works everywhere I tried. The
  segmentation at 16 nm is fine.
- L2 edges between non-face-adjacent chunks (a possible "manual merge fake edge" signal): 0-2 per
  segment, all centroid artifacts, never at the cut. Chunk grid origin = `bounds_nm_xyz[0]`. Dead end.
- At bracketed cuts (known within ~4 um from too_far/hits), EM with the mask shows the merge only
  subtly (a mask bridging a membrane in 1-2 sections). It is hard to judge by eye at 8 nm; I did
  not try an EM step.
- In too_far cases the proofreader's mean point lies >2 um from a cut that our +-2 um pair did
  bracket. Their points are not symmetric around the cut, so even perfect localisation caps the score.

### Ideas not yet tried
- EM confirmation of the 2-3 junction candidates nearest the step-3 pick (8 nm, mask outline, several
  sections; ask which candidate shows the mask crossing a membrane).
- Step 1 is now the main limit (the samples agree but are wrong). Try giving step 1 the attachment
  colouring for 2-3 different F/M hypotheses and let Claude choose between them.
- Probe budget used this round: ~$10.7 of $20, 51 of 250 runs.

---

# Round 1 notes (h001 = v7, started from h000/v6)

## Round 1 (v7): what changed and why
I started from h000 (the only earlier harness and the current best). Its own measurements said the
bottleneck is localization along the F->M path, so I kept its pipeline and changed:
1. **Depth-coloured projections** (`render.projection(depth=True)`): mesh points are coloured by the
   coordinate perpendicular to the view (turbo colour bar). Path, labels and markers are now black,
   magenta and brown so they stand out. Prompts explain the colouring: neurites that cross in
   projection with different colours do not touch. Applied to step 1, step 2 and step 3.
2. **Source/sink offset 1.2 -> 2.0 um** along the path (`pathmode.OFFSET_NM`). The side check needs
   the true cut between the two points, and with +-1.2 um only very precise picks could pass. +-2 um
   matches the 2 um hit radius on the midpoint.
3. **Step 2 = median of 3 parallel samples** (`N_STEP2`; same images, rendered once and shared, which
   also keeps the prompt cache warm), then step 3 as before.
4. **Step-1 consensus fix:** h000 took the medoid of the merge estimates X even when that sample's X
   lay far from its own F->M path (one seen 112 um off, so step 2 zoomed in at F). Samples whose X is
   >8 um off their own path are now dropped from the medoid when possible.
5. Prompt: two somata fused side by side (a two-lobed blob with two neurites) -> cut between the lobes
   (this is what t_724e8afd's true cut looked like).

Cost about $0.15 per task, wall time 30-55 s.

### Measured (score_train, all 50 train tasks)
| harness | hits | too_far | sides_not_separated |
|---|---|---|---|
| h000 (official feedback) | 1 | 1 | 48 |
| v7 without item 5, run 1 | 1 (t_93c3dd16) | 6 | 43 |
| v7 final, run 2 | 2 (t_93c3dd16, t_0d3d50b8) | 2 | 46 |

`too_far` means the two points DID straddle the true cut but their midpoint was >2 um from the
proofreader's mean point. Across both v7 runs the cut was bracketed 11 times in 100 task runs
(3 hits + 8 too_far), against 2 in 50 for h000. Run-to-run variance is large (6 vs 2 too_far on the
same code apart from one prompt line). I count it as a modest real gain, not a sure one.

### Ideas tested this round and dropped (measured, not in the harness)
- **Mesh "seam" detector.** Some segments' meshes split into a few large connected components (after
  merging duplicate vertices) that the L2 graph still joins across a chunk boundary, with ~100 nm
  gaps. The hypothesis was "two cells touching across a chunk boundary". Cutting at the bridging seam
  scored **0/18** on the tasks that have one (all `sides_not_separated`), so these are meshing
  artifacts, not the merges. Do not retry.
- Soma detection by voxelizing the surface at 300 nm + 2D hole filling along all three axes + EDT
  (r >= 1.8 um). It still missed obvious somata (t_724e8afd, t_d488c805, t_a68669f5) and flagged thick
  trunks and glia. Not used.
- Looking at the EM (16 nm) at bracketed `too_far` cuts (by eye), the merge was not obvious in
  single slices. An EM step would need careful views and a measurement I could not afford this round.

### What remains (for next rounds)
- Too_far cases show the proofreader's mean point can sit a few um from the cut; nothing to do there
  except localize better.
- Step 1 (which part is foreign) is right about 60% of the time (h000 measurement); localization
  along the path within +-2 um only about 20% of those. Both need new evidence (EM views at path
  junctions, better soma detection), not prompt tweaks.
- Probe budget this round: ~$15.8 of $20, ~120 of 250 runs used.

---

# Earlier notes (v6, first session)

## Task recap
One segment per task at time T; it holds a false merge, and a human split it right after T. Return
sources and sinks. Hit = all points on the segment, sources/sinks on opposite sides of the true cut,
**and** the midpoint of the closest source–sink pair within 2 µm of the mean of the human's points.
The miss reasons `sides_not_separated` and `too_far` come back per task, and the side check runs first.

## Current design (v6), `harness.py` + `pathmode.py`
1. `world.mesh(root)` → `geometry.build_skeleton`: voxelize mesh vertices and face centroids at
   400–900 nm (resolution adapts so the volume stays ≤ 24 M voxels), close, fill holes, EDT, then
   `skimage.skeletonize` → voxel graph (26-connectivity, edge weights in nm). Takes 1–7 s.
2. Step 1 (3 parallel Claude calls, effort medium): three gridded projections (top x-y, front x-z,
   side z-y; matplotlib scatter of mesh vertices; grid labelled in µm; thick-EDT spots marked as
   possible somata). Claude returns `foreign_point`, `main_point` and `merge_point` in µm. Consensus is
   the sample whose merge point is the medoid of the three.
3. Shortest skeleton path F→M (the cut must lie on it if F and M are right).
4. Step 2: zoom ±15 µm around the path point nearest the merge estimate, with numbered labels every
   2 µm along the path, plus a whole-segment view with the path. Claude picks a label.
5. Step 3: zoom ±5 µm, labels every 0.75 µm. Claude refines the label.
6. Source = path point 1.2 µm toward F and sink = 1.2 µm toward M, each snapped (`place.snap`) to the
   nearest segment voxel in a 16 nm segmentation cutout (it prefers voxels ≥2 px from the boundary).
7. Fallbacks: if path mode fails, cut the largest-third-branch junction of the junction tree; if
   that fails too, `_emergency` puts two snapped points on adjacent L2 nodes. Every exception is
   caught, so the output is always a well-formed split.

Cost is about $0.11 per task (5 Claude calls; the system prompt of about 1.1k tokens is cached and
shared across tasks). Wall time is 25–50 s.

## Measured results (score_train)
| version | what | set A (25) | set B (25) |
|---|---|---|---|
| v1 | rank big junctions (3rd-largest branch cable); Claude picks junction + foreign branch from coloured branch views | 0 | – |
| v2 | step 1 F/M/X + one ±15 µm label pick (2.5 µm labels) | 1 | – |
| v3 | v2 + snap cut to blank-EM-section crossing at a junction | 0 (and slow: up to 700 s) | – |
| v4 | v2 step 1 + multicut-preview images of junction candidates on the path | 0 | – |
| v5 | v4 + if an X-shaped junction lies on the path, cut it (sources on one straight pair, sinks on the other) | 0 | – |
| **v6** | 3× step 1 consensus + ±15 µm pick + ±5 µm refinement | **1** | **2** |

v6 overall: **3/50 = 6%** on train. The hits were t_93c3dd16, t_67920d82 and t_724e8afd.

Diagnostics. These are variants of my own harness, used only as aggregate measurements:
- Source at Claude's F and sink at M (far apart) → `too_far` on 15/25. So step 1 brackets the true cut
  in about 60% of tasks: Claude usually identifies the two parts correctly.
- Source/sink at ±8 µm along the path around the step-2 label → true cut inside that window on only
  5/25. **The bottleneck is localization along the F→M path** (paths are 50–400 µm long), not
  identifying the parts.
- Because source and sink sit only 2.4 µm apart, `sides_not_separated` mostly means "wrong place on the
  path", not "wrong parts".

## Things learned about the data / API
- `world.em` at resolutions coarser than 16 nm (32, 64, 128 nm) fails with a server
  `OutOfBoundsError` (HTTP 500). Use 16 nm or 8 nm.
- Missing (blank) EM sections are whole-section defects (blank over ≥40 µm), recurring every ~12 µm
  in z in the regions I checked. Neurites crossing them are common, so "junction at a blank section"
  is not a selective merge cue (v3 measured 0/25).
- The mesh hole-fill does not fill soma interiors reliably (EDT max stays ~1.5–2.5 µm even on clear
  somata), so `find_somas` is weak. Small somata (r ≈ 1.5–3 µm) are missed.
- `approximate=True` L2 nodes are leaf scraps at chunk boundaries; they carry no recency signal.
- X-like junctions (≥4 arms, two anti-parallel pairs) are rare (0–3 per neuron). One coincided with a
  true merge (t_93c3dd16), but cutting "pair vs pair" there was wrong, while cutting along the path
  was right.
- Several "obvious" foreign parts (for example a neurite entering a glia-like mass, t_0d20a0df) were
  not where the proofreader cut.
- Supervoxel-interface darkness (EM intensity along boundaries between supervoxels of the segment) is
  noisy: there are many interfaces inside every neurite. Not used.

## Ideas for next revisions
- Localization along the path is where the gain is. Options:
  - an EM check at the 2–4 junctions nearest the step-2 choice: render 16 nm EM slices with the
    segment mask and ask whether the mask spans two cells;
  - a mesh view coloured by depth, so crossings are not confused in projection;
  - more step-2 samples with a vote.
- Better soma detection (2D per-slice fill of segmentation cutouts at thick L2 nodes) would help the
  multi-soma tasks (t_3e4ba717, t_4bac8d5d, t_b8300b29 have two somata).
- Unused modules kept for reference: `defects.py` (blank/decorrelated section scanner), `xmode.py`
  (X-junction detector, `harness.x_points`), and the junction-tree candidate code in `geometry.py`
  (used only in the fallback).
- Probe budget used: 225 of 250 runs, about $13 of $20.
