# FlyWire split harness — notes (h007 candidate = v13, round 7; started from h006/v12)

## Round 7 (v13): what changed and why
**Started from h006** (rejected: train 8/50, val 4/25), not from h004 (train 5/50, val 5/25). The val
difference is one task, which is noise, while h006 had the best train score so far and the most
brackets (8 hits + 4 too_far against h004's 5 + 3). Its support rule and anchored chain are kept
unchanged (see the round-6 notes below). **The only behavioural change in the shipped harness is the
source/sink pair** (`pathmode._pair_points`):
- Offsets go up to 5 um (2, 2.5, 3, 3.5, 4, 5 um; h006 stopped at 3.5). Each side is snapped at every
  offset, and pairs may be asymmetric (|d_F - d_M| <= 1.5 um). The rule is the same as h006's: take
  the widest pair whose snapped midpoint is at most 0.3 um farther from the cut point than the
  2 um pair's. Reason: the side check needs FlyWire's cut surface between the points, and the hit
  radius checks only the midpoint.
Code that is present but switched OFF (it measured worse; see below): junction markers in step 1
(`JUNC_MARKERS`, `_junc_pos`, `harness.N_JUNC` (junctions are still computed and logged)),
anchored chains for every hypothesis (`ANCHOR_ALL`), and the junction tournament (`JTOUR`, `_jtour`,
`P_JTOUR`). Prompts are h004's/h006's (identical) plus the unused `P_JTOUR`.

## Measured this round (probe $20 used up; dev scripts and data in /work/dev, not kept)
Approximate cut locations for 16 train tasks come from the hit/too_far decisions of h004 and h006
(`known.json`, midpoints within ~2 um of the truth for hits). That set is biased: it holds the tasks
earlier harnesses could solve, so a fresh run of the SAME harness re-hits only ~30-40% of them (h004 hit
2 of h006's 8 hits and h006 2 of h004's 5).

1. **Skeleton junction prior** (dev/junc.py, no LLM): `harness.candidates(jt)` (junctions whose
   third-largest branch is >= 3 um, 5 um NMS, sorted by that branch) has a junction within ~3.6 um of the
   known cut in 14/16 known tasks, rank 0 in 6, rank <= 2 in 9, rank <= 7 in 12 (ranks 16, 20, 30 for
   t_3e4ba717, t_724e8afd, t_e480ed69). On ALL 50, though, a $0 heuristic probe that cuts at junction J0
   (sources on the third branch, sinks on the others) scored **1/50** (+2 too_far). The prior is weak
   outside the biased set.
2. **v13a: junction markers J0-J9 in step 1** (Claude may name one as the merge point; its exact
   position replaces the grid-read X; a junction-anchored chain skips the +-20 um mid zoom) **+ anchored
   chains for every hypothesis**. score_train: **1/12** (t_0d3d50b8, h004 2/12 and h006 2/12 on the same
   tasks) and **0/12** (h004 3/12, h006 6/12). Total 1/24 against 5/24 and 8/24. Why: (a) with an
   anchored and a global chain per hypothesis, an alternative hypothesis gets support 2 from its own two
   chains agreeing, so the support rule picked wrong alternatives (t_67920d82, t_7b681125, t_93c3dd16 had
   a candidate within ~1-4 um that lost); (b) step 1 often named the same wrong junction in all 3
   samples (t_3e4ba717 J1 x3 at 31 um, t_a40158c1 J3 x3 at 65 um). The markers did not fix step-1
   errors; the consensus usually matched h006's wrong consensus. Dropped.
   **Lesson: support must count independent evidence (different hypotheses or step-1 samples), not
   several chains from one hypothesis.**
3. **Junction tournament** (dev/jtour_test.py, local): +-6 um depth-coloured top and front close-ups of
   the top 10 junctions in one call, each scored 0-10 for "merge site", 2 samples. On 12 known tasks the
   top-scored junction was the one at the cut in **3/12** (chance ~1.2/12). Plain rank 0 (geometry) was
   right in 6/12 on the same tasks. The score at the true junction was often 2-3. Local mesh close-ups of
   junctions do not let Claude tell the merge from a normal fork. Dropped (code kept, off).
4. **Shipped version (h006 + wider asymmetric pair)**, score_train on 9 tasks that h006 bracketed:
   **4/9 hits** (t_67920d82, t_7b681125, t_6497c338, t_9530af2d) + 3 too_far (t_0d3d50b8, t_6e7e8d43,
   t_e480ed69) + 2 sides_not_separated. That is 7/9 bracketed. h006 on the same 9: 6 hits + 3 too_far;
   h004: 3 hits. t_6497c338 and t_9530af2d went from too_far (h006) to hit. t_0d3d50b8 and t_6e7e8d43 went
   from hit to too_far, with midpoints only 0.5-0.7 um from the earlier hits' midpoints. Hit vs
   too_far is decided by sub-um differences in the chosen cut position k, not by the pair. Chosen
   offsets: 2 um in 5 tasks, 2.5 in 3, 3 in 1, 4 in 1. Plus 1 crash check (t_b8300b29, miss as before).
   Within noise. Not a demonstrated gain over h006, but no sign that the wider pair hurts.
5. Tried a "midpoint first" pair rule (minimise the snapped midpoint's distance to the cut, small bonus
   for width). Offline on 5 probed tasks it changed the midpoint by <0.05 um: the 0.3-1.4 um midpoint
   offsets come from snapping perpendicular to the path, which asymmetric offsets cannot correct. It
   also chose narrower pairs, so I reverted to the width-first rule.

## Ideas for next rounds
- Per-task outcomes are close to coin flips. On 16 known tasks the right location was among the
  candidates in most runs, and the losses are selection (support rule / judge) and step 1 recall.
  Never-found tasks (~34/50) need a different step 1, not more chains.
- Independent-evidence support: run step 1 twice with different renderings (e.g. rotated views) and count
  support per independent hypothesis source, not per chain.
- Budget: v13 costs ~$0.50/task. $20 of probe buys ~35 task runs. $0 heuristic probes (no LLM) are
  possible and only use task runs (cap 250).

---

# FlyWire split harness — notes (h006 candidate = v12, round 6; started from h004/v10)

## Round 6 (v12): what changed and why
Started from h004 (current best: 5/50 train, 5/25 val). h005 (debiased judge, N_HYP=5) was rejected,
and its changes were not taken over. Diagnosis: from the hits and too_far results of h004, h005 and
this round's probes I collected an approximate cut location for 12 train tasks (in /work/dev/known.json,
not in the harness). Comparing every run's step-1 hypotheses, localised candidates and final choice
with those locations (4 runs x 12 tasks) gave three findings:
1. **Step 1 is fairly stable across runs; localisation and selection are not.** The consensus X
   is the same within a few um in every run (e.g. t_6497c338: (848,288,199) in all 4 runs, ~4 um
   from the cut). The final cut still swings from 0.7 um to 66 um, because step 2g (whole-path label
   pick) ignores X and wanders off, and because the judge picks among the candidates.
2. **Agreement between localisation chains is evidence.** When several chains (hypotheses) land on
   the same place (support >= 2), that place was usually the cut. The judge sometimes switched away
   from it unanimously to a support-1 candidate (t_0d3d50b8 in 3 of 4 runs: it always prefers a far
   candidate there).
3. **Right place, wrong sides.** In 2 runs the chosen cut was within ~0.6-2 um of the known one but the
   2 um pair did not straddle FlyWire's cut (t_6e7e8d43 in h005: the h004 and h005 pairs differ by 0.6 um,
   one hit, one missed). In t_93c3dd16 the path crossed the right junction along two arms of the same
   cell (foreign neurite passes the contact in z); not fixed (see "tried and dropped").
Changes (all in `pathmode.py`):
- **Anchored chain** (`ANCHORED`, `mesh_path_mode(anchor=X)`): the primary hypothesis is also
  localised from its step-1 merge estimate X: start at the path point nearest X (skip if >8 um off the
  path), skip step 2g, always run the +-20 um mid zoom (2 um labels) and the fine step (3 samples each).
  It becomes one more candidate (`hyp "0a"`).
- **Support-based selection**: candidates (merged at 3 um, as before) are sorted by support (number of
  chains that land there; ties keep the old order, consensus first). If the top support is >= 2 and
  unique, the judge is skipped. Otherwise the judge runs as in h004 (unanimous switch), but may only
  switch to a candidate with the same support as the primary.
- **Wider source/sink pair** (`_pair_points`): pairs at +-2, 2.5, 3, 3.5 um along the path are snapped;
  the widest one whose midpoint is at most 0.3 um farther from the cut point than the +-2 um pair's
  is used. Since the side check needs FlyWire's real cut surface between the points and the hit radius
  only checks the midpoint, a wider pair brackets more often at the same midpoint. Hairpins (where the
  wide pair's midpoint moves) fall back to 2 um. In the 24-task run: 2 um in 12 tasks, 2.5 um in 7, 3 um in 4, 3.5 um in 1.
Cost ~$0.55/task (h004 $0.45), wall 80-250 s.

### Measured (score_train; the whole $20 probe budget)
| run | tasks | hits | notes |
|---|---|---|---|
| wider pair only (first version: absolute 0.7 um midpoint tolerance, mostly fell back to 2 um) | 12 known | 1/12 | h004 5/12, h005 4/12 on the same tasks; misses were candidate swings, not the pair |
| + anchored chain (no support rule yet) | 12 known + 12 others | **4/24** (t_67920d82, t_6e7e8d43, t_97340ebf, t_7b681125) | h004 5/24, h005 4/24 on the same 24 |
| final (all three changes) | t_0d3d50b8, t_97340ebf | 1/2 | t_0d3d50b8 hit (support rule kept the support-2 cut the judge used to leave); t_97340ebf ran into the exhausted probe budget (402 on the judge) |
Retrospective check of the selection rule on the logged candidates of the 4 runs x 12 known tasks
(judge votes as logged): the chosen cut lands within 1.6 um of the known one in 25 of 48 task-runs with the
support rule, against 22 of 48 as chosen (+4: t_0d3d50b8 x3, t_6497c338; -1: t_6e7e8d43 in h005, where a
support-2 cluster was wrong). In the 24-task run the anchored chain put a candidate within 1 um of the cut
where the global chain did not on t_6497c338, and missed on t_6e7e8d43 and t_97340ebf, where the global chain
found it. The support rule is what turns these extra candidates into a gain. All of this is
within run-to-run noise on train (h004 vs h005 vs v12 give 4-5 hits per 24 tasks); the gain is argued from
the candidate-level analysis, not demonstrated by the score.

### Tried and dropped this round
- **Arm check at the chosen cut** (code in /work/dev/arms.py): split the mesh inside a 5 um ball minus a
  1.5 um core into arms, colour them, and ask Claude to group the arms by cell (override the path pair
  only when it is unanimous). On t_93c3dd16 the passing foreign neurite and the main cell's branch fall
  into the same arm, because they touch inside the ball, so the decomposition cannot express the right
  split. Dropped. A fix would need arms defined by geodesic branches, not ball components.
- EM slices at a known cut (t_93c3dd16): the contact is between sections in z (the hit pair differs by
  2.4 um in z), so a single-section EM view does not show it.

### Ideas for next rounds
- Count support with a looser radius (~6 um) and/or let a 2-of-3 judge majority switch between
  equal-support candidates: on t_6497c338 three candidates 5-8 um apart surrounded the cut while a support-1
  far candidate stayed primary; the judge voted 2 of 3 for the right one.
- Anchored chains for the alternative hypotheses too (their X is sometimes within 2-4 um of the cut:
  t_028595c7, t_0df0b3e5, t_724e8afd).
- Budget: about $0.55 per task run, so $20 buys ~36 task runs; there is no room for a 50-task A/B test.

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
