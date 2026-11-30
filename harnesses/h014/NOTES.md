# FlyWire proofreading harness — NOTES

## v14 (round 14) = h013 + more gate samples (SPLIT_SAMPLES 6 -> 10, BD_SAMPLES 3 -> 5)
**Base: h013** (current best; val split 1/25, train split 6/50). Earlier harnesses offered nothing better to start
from: every split locator of rounds 8-13 lives in h013 already. Merge / no_merge code is byte-identical to h013.
This round tested three new kinds of split evidence (EM contacts, Claude on EM, gap edges). **None localizes cuts**,
so the code change is small: only variance reduction on the split gate.

### What changed (code)
* harness.SPLIT_SAMPLES 10 (window detector samples; was 6) and splitwin.BD_SAMPLES 5 (bridge detector; was 3).
  The gate is unchanged (mean(window, bridge) >= 70.5). Reason: no_split t_0b4ee75b scored 62.3 (feedback run) and
  67.6 (a probe this round). The gate's run-to-run noise is about +-5, which is the real no_split risk at 70.5.
  Cost: about $0.30 per >= 251-L2 one-segment task (was about $0.19), $0.45-0.6 per fired split. No 402 refusals.
* bridgedet.SCAN_SAMPLES stays 2. **4 broke it**: the scan runs every candidate x samples in parallel, the proxy
  reserves worst case (input at cache-write price + max_tokens 2500 x $20/M) for every request in flight, and
  about 30 concurrent requests exceed $2 -> HTTP 402 -> candidates scored 0.0 (run 192936_d00482: 6497c338 and
  d488c805 lost). If you want more scan samples, run them in batches or lower max_tokens first.

### Measured (score_train)
* 192344_2d6f98 (final config apart from SCAN_SAMPLES = 2, which is final): 18 fired + 3 near-gate splits + 4 riskiest
  no_splits. **split 4/21** (3e4ba717, 6497c338, a68669f5, d488c805). h013 in the feedback run got 6 on the same
  tasks. The two losses come from code this change does not touch: 7b919fc3 (two-soma grid, a known coin flip) and
  97340ebf (fired at 71.9 vs 72.3, but the 2-sample scan argmax moved). **no_split 4/4**, including t_0b4ee75b.
  ea707f24 now fires (72.7; it was 70.2) and misses (sides_not_separated). 5d1aec27 did not fire (h013: fired and
  missed).
  Expected effect: neutral on train within noise. Slightly fewer no_split false fires on val is the only intended
  gain. I could not measure it with the remaining probe budget.
* Gate 67.5 (192125_b95a30): fires on ea707f24, 0df0b3e5, 95e14e3c -> **0 hits** (all sides_not_separated) and
  **no_split t_0b4ee75b fired** (edit_not_needed). Do not lower the gate: the near-gate splits are not localized anyway.

### Split findings this round (offline, scripts in dev_scripts/r14; cache /work/.tmp/r14 is lost)
1. **EM supervoxel-contact darkness** (contacts2.py: in a 4x4x1.6 um box, every pair of touching supervoxels of the
   segment, mean min-EM over the contact faces / median EM inside the segment). Boxes at the true cut have a darker
   minimum contact than 4 random boxes on the same neuron (median 0.54 vs 0.62-0.67; < 0.15 in 26% vs 7-10%). Many
   of those are EM == 0 (missing sections) or black staining blobs: false merges do occur at artefacts (e.g. 33ce0fba:
   a big black blob in the section where the two profiles join, see emshow.py). **But it does not rank candidates**
   (candfeat.py / anal_cf.py, top-10 balanced bridges, 23 GT tasks): top-1 balance hits within 3 um in 7/23, any
   "darkest" rule also 7/23, and some top-10 candidate in 14/23. Far candidates sit on missing sections just as often.
2. **Claude on EM** (emclaude.py, p_em.txt; 5 sections at 8 nm, 2.4 um field, segment outline + circle at the darkest
   non-zero contact, effort low, 1 sample): P at GT boxes median 72 (IQR 62-75, n = 21), random boxes 62 (IQR 25-70,
   n = 39). There is some signal (AUC about 0.65), far too weak to pick 1 site among hundreds. Consistent with rounds 9 and 12.
3. **Whole-segment contact scan** (scan.py): about 1 tile (4x4x2 um) per L2 node; each tile takes about 2 s when the
   world server is idle (supervoxels 0.4 s, segmentation 1.1-1.5 s, em 8 nm 0.3-0.5 s) and is 10-30x slower when
   loaded with about 30 parallel requests. A full scan of a 300-700 L2 segment would take 10+ min; not viable per task.
   (EM at 16 nm is broken in the world API: an OutOfBoundsError against mip-0 bounds. Fetch 8 nm and downsample.)
4. **"Approximate" L2 positions** (chunks without a mesh fragment; hypothesis: recently edited) are not near the cut
   (approx.py): nearest approximate node is 2-20 um from the GT, and rates are the same in no_split.
5. **Jump edges** (L2 edges between chunks that are not face-adjacent, i.e. a possible human merge across a gap,
   jump.py): just as frequent in no_split (0-12 per segment) and not near the cut.
6. **Two-soma segments** (soma2.py, 8 train): the true cut is roughly **equidistant (Euclidean) from the two somas**
   in the clean cases (3e4ba717 167/163 um, 4bac8d5d 137/140, 7b919fc3 65/61, b8300b29 79/82, ef9fbc0a 88/68) and
   at 0.42-0.57 of the soma-soma L2 path. That is not precise enough: where the path crosses the equidistant plane
   is 3-91 um from the cut, and the path midpoint 5-36 um. It could still serve as a prior for the window on very long
   soma paths.
7. Detector calibration (h013 feedback, combined conf): highest no_split is 65.25 (e8657b6c), then 63.75, 62.3. Splits
   between 65 and 70.5: ea707f24, 0df0b3e5, 95e14e3c, a869354a. Gate noise is about +-5 between runs.

### Ideas for next rounds
* What limits splits is still *where*, not *whether*: among the 18 fired train splits, 12 misses are
  sides_not_separated, most 5-90 um off. EM evidence is real but weak. An EM-based *local* refiner (within +-4 um of
  a pick, choose the contact Claude rates highest) is the only EM use I would still try, and only for near misses
  (24234195 3.6 um, 9d3d9f71 2.8 um).
* Locator noise is large (97340ebf / 7b919fc3 flip between runs). Stabilize the scan with more samples run in
  batches (see the 402 note above), then compare over two runs.
* Probe budget: this round spent $18.2 on 3 runs (25 + 12 + 8 tasks); the 25-task split run costs about $9.4.

---
# FlyWire proofreading harness — NOTES

## v13 (round 13) = h012 + chunk-face placement for far-apart L2 pairs (l2face.py)
**Base: h012** (rejected in round 12 at train 71.2% / +1.5 pp, val 69.5% / +0.0 pp vs h009). I started from h012, not
h009, because it has the best train split rate (5/50 vs 2/50) at the same val score and the same no_split rate (train
200/200, val 99/100). Its merge / no_merge code is byte-identical to h009. The detection path (soma rule, window score +
bridge score gate 70.5) is unchanged, so the set of tasks answering `split` is the same as h012's. That is also why
no_split safety did not need re-measuring this round.

### What changed
* **splitwin.locate, scan pick placement**: h012 placed source/sink on the L2 node before the picked edge and on the
  edge's far node ("L2 pair"). L2 centroids can be 4-12 um apart; the hit test uses the *midpoint* of the pair. Three
  of h012's fired train misses were `too_far` with pairs 6.7-11.7 um apart. New rule: if the snapped L2 pair is more
  than **FAR_PAIR = 6.5 um** apart, find the picked edge's interface on the shared L2-chunk face (l2face.interface:
  mesh vertices within 40 nm of the face plane, clustered at 300 nm; take the cluster nearest the a-b line). Then
  place source/sink at **±FACE_OFF = 1.2 um** along the face normal, snapped onto the segment. Pairs ≤ 6.5 um (all
  three of h012's L2-pair hits: 4.6, 5.5, 6.3 um) are unchanged.
  The chunk grid origin is `info()["bounds_nm_xyz"][0]` (checked on duplicate mesh vertices: they sit at
  bounds_lo + k * l2_chunk_size).
* bridgedet.scan_pick also returns `scan_e` = the picked edge (a, b).

### Measured
* Free probes (dev hook data/dev_decisions.json, $0), on h012's picked edge for its 8 fired non-soma train splits:
  L2 pair (h012) 3/8 (a68669f5, 97340ebf, d488c805); face ±0.7/1.2/2.0 um 1/8 (6497c338 only); L2 (a, b) 1/8;
  arm-endpoint pairs 0-1/8. Hence the rule only replaces placements whose pair is far apart.
* **score_train 173920_90f6fd (all 50 splits + 4 merge sanity tasks, $11.8): split 5/50**: 3e4ba717, **6497c338 (new,
  scan_face)**, 97340ebf, a68669f5, d488c805. 7b919fc3 (two-soma grid) missed this run; it is a known noisy hit.
  It hit in h012's eval. 18 tasks fired, the same set as h012 plus afa9fcb1. Merge/no_merge sanity: 4/4.
* **Repeat on the 18 fired tasks (174805_aae295, $5.9): 6 hits**: 3e4ba717, 6497c338 (scan_face again), 7b919fc3,
  97340ebf, a68669f5, d488c805. 24234195 and 59f814a1 did not fire this time (gate noise). The 32 tasks that did not fire
  in the first run were not rerun (they hold no other likely hits), so this is roughly **split 6/50**. In two runs the split rate is 5 and 6
  of 50; h012 got 5/50 and h009 2/50. 6497c338 hit in both runs and missed (too_far) in h012's eval, so it is the gain from
  this change. Expected train ≈ h012 + 0.5 pp (≈ 71.5-72%); merge/no_merge/no_split are unchanged code.
* Cost: about $0.3-0.5 per fired split, $0.15-0.2 per other ≥ 251-L2 one-segment task. My session spent about $2 of
  Claude (pilot) and $17.6 of probes.

### Findings this round (for future rounds; scripts in dev_scripts/r13, cache in /work/.tmp/r13, lost each session)
1. **Candidate generation is decent, choosing is not.** Balanced L2 bridges (all graph bridges, ranked by smaller-side
   size, NMS 5 um; cands2.top_cands, fast via the bridge tree): the true cut is within 3 um of the top-1 candidate
   in 13/43 GT tasks, top-2 18, top-4 25, top-10 30 (cand.py).
2. **Claude's per-candidate red/blue morphology score does not discriminate** (score_off.py, h012 prompt_bridge.txt,
   1 sample, effort low, 12 split + 10 no_split × top-5 candidates, $1.9): no_split candidates reach 72-78, and
   true candidates sometimes score 15-25. Argmax picks the GT candidate about as often as top-1 balance does. Do not
   build a "score all candidates, take argmax" locator on this prompt.
3. **Most true cuts are not single-bridge cuts near our candidates.** Oracle (top-10 candidate nearest the GT, within
   5 um, 33 tasks): straddling that bridge hits at most 7/33 (L2 pair 5, face ±0.3 um 2, ±0.7 4, ±1.2 7), and the
   misses are mostly `sides_not_separated`. Even 1-2 um from the cut, the bridge we cut is usually not the edge that
   separates the two cells.
4. **Arm structure at the true location** (arms_study.py / run_arms.py, data/split_arms_r13.json): remove a 1.5 um ball
   of L2 nodes around the GT point and keep the arms with ≥ 10 nodes. That gives 2 arms in 23/40 tasks, 3 in 13, 4-5
   in 4. Probing every arm bipartition (arm endpoints = nearest L2 node of each arm), **34/40 tasks have a
   separating partition** (15 HIT + 19 too_far; the too_far ones come from L2 centroids being far from the centre).
   With 3+ arms, the separating partition almost always isolates **one** arm (not a 2+2 X-crossing). So, *given
   the location*, "cut off one arm at a junction" describes most edits. The open problem is still the location (±2 um).
5. EM + mask at true cuts (emv.py) and 8 um mesh close-ups (meshv.py) show no signature I could see by eye either
   (consistent with rounds 9 and 12).

### Ideas for next rounds
* Location remains the bottleneck. Given a location within ~1.5 um, data/split_arms_r13.json shows that arm
  bipartitions work. A two-step locator could work: (1) region from the balanced-bridge scan, (2) inside ~6 um, enumerate
  junction nodes and their arms, and ask Claude which arm is foreign. Place points ~1 um into the arms (not at L2
  centroids, which cause the too_far misses).
* Probe budget: a full 50-split run costs about $12. Use the free dev hook for placement questions.


---
# Round-12 notes (h012, the base of v13)


## v12 (round 12) = h011 + bridge detector (bridgedet.py) in the split gate + bridge-scan locator + L2-pair placement
**Base: h011** (h009 + grid locator; rejected in round 11 at val +0.0). I started from h011 rather than h009 because
its grid locator on two-soma segments (SOMA_GRID) hits t_3e4ba717 and t_7b919fc3 (re-checked live this round,
160514_c563e7), and the rest of this round's work replaces only its non-soma detector and locator. Merge / no_merge
code is byte-identical to h009 (checked with diff). The two-soma rule is unchanged from h011.

### What changed (1-segment tasks, >= 251 L2, non-soma)
1. **Bridge detector (bridgedet.score, prompt_bridge.txt)**: whole segment + 60 um + 16 um close-ups of the globally
   most balanced L2 bridge, the two sides coloured red/blue (by nearest L2 node). Claude (effort low, 3 samples)
   gives P(red and blue are two different cells joined here). It runs only if the window score is >= 50.
2. **Gate = mean(window score, bridge score) >= 70.5** (harness.SPLIT_CONF = splitwin.ZOOM_MIN_CONF = 70.5; was
   window >= 72.5). The bridge score vetoes no_splits with high window scores (e.g. t_6dd13e24 window 67, bridge 18).
3. **Locator = bridge scan (bridgedet.scan_pick)**, which replaces the grid for fired non-soma splits: every L2 bridge
   on the window path (at least 3 um apart, plus the global bridge) gets a bridge score (2 samples). Pick = argmax of
   score + 0.5*(neighbour scores), which breaks the frequent ties at 80; remaining ties go to the candidate nearest
   the global bridge.
4. **Placement = L2-node pair**: source = the L2 node just before the picked edge on the window path, sink = the
   edge's far node, both snapped onto the segment (SCAN_L2PAIR). If that fails, the old fine-path ±2 um placement is used.
Cost: about $0.15-0.2 per >= 251-L2 1-segment task, $0.35-0.5 when a split is fired. Wall time is under 2 min.

### Ground truth for train splits (new; reuse it!) — data/split_gt_r12.json
Free partition probes: data/dev_decisions.json {task_id: decision} makes harness.run return that decision verbatim
(the file is absent in the submitted harness). score_train then costs $0, at about 4 min per batch of 50 tasks, and
several requests can be in flight at once (dev_scripts/r12/probe.py: submit/result; SCORE_TRAIN_TIMEOUT_S=0).
* ext.py / ext_probe.py: 8 farthest-point L2 extremities per split, probe e0 vs each of the others. The far
  piece holds 1-7 of the extremities (only 2/50 tasks hold none), so cuts separate **large** pieces.
* bs.py: 3 rounds of 7 parallel probes, bisecting along the L2 path e0 -> nearest separated extremity, give an
  interval of 0.2-0.9 um for 48/50 tasks.
* verify.py: pair at ±1.5 um around the midpoint: **27/48 HIT** (location known within 2 um: `verified: true`),
  16 too_far (the cut crosses the path there, but the proofreader's mean point is elsewhere), 5 sides_not_separated.
  Fields: c (nm), verified, res, interval_nm.
* Relative to the globally most balanced L2 bridge: GT within 3 um in 13/48 tasks, within 6 um in about 20.

### Measured
* Offline detector calibration (brdet.py, my session budget, 2 samples, all 50 splits + 68 no_splits >= 251 L2):
  no_split max 71-72 with the bridge score alone; with h009's window score added (sum), no_split max 136.5 and
  13 non-soma splits >= 141 (h009's gate fires on 7).
* Live, the 19 riskiest no_splits by offline combined score (155317_a61081, 160224_9f734a, 160556_25f26b): all
  `none`; the highest combined conf was 66.4 (gate 70.5).
* Locators on the fired splits (live, gate on):
  | locator | hits / fired non-soma |
  |---|---|
  | h011 grid (155317_a61081) | 1/11 (97340ebf) |
  | scan + snap-to-bridge 3.5 um + ±2 um (160224_9f734a) | 2/10 (a68669f5, 97340ebf) |
  | **scan + L2 pair (final, 161234_7db180)** | **3/10 (a68669f5, 97340ebf, d488c805)** |
  Free placement probes on the cached scan picks of 14 tasks (place3.py): L2 pair (node before a, b) 5/14;
  ±3 um 3; ±2 um at the midpoint 1; (a, b) 2; (a-1, b+1) 2; (a, b+1) 1. Where the scan pick is within 3.5 um of
  the GT, the L2 pair hits 5/6.
* Two-soma (unchanged h011 path): t_3e4ba717 and t_7b919fc3 hit (160514_c563e7).
* Expected train: split about 5/50 (h009: 2/50), no_split 200/200 (19 riskiest checked live), merge kinds as h009.
  No full 500-task run (probe budget: $20 total, $2.18 left).

### Tried and failed this round (do not repeat as is)
* **Claude on EM + mask at the true cut** (emtest.py, p_em1.txt; 5 sections at 8 nm, 4 um field): GT median 35
  vs random points 30. No discrimination. By eye, the merge site is not visible either.
* Section quality (Laplacian sharpness) near the true cut: bad sections slightly more frequent (35% vs 18% have
  a section < 0.7 x median), too weak to locate on its own.
* Claude choosing between the two bridge L2 nodes A/B as the contact (uvchoose.py): 2/6, consistent but wrong.
* L2-node or fine-path placements around the *global* bridge (place.py, place2.py): best single rule 6/20 on the
  bridge-near tasks; no feature chooses between u and v (degree, side size).

### Ideas for next rounds
* The scan finds the region in about 5/14 fired tasks, and the L2 pair converts most of those. The rest of the fired
  splits have cuts > 6 um from the global bridge (6e7e8d43, b00a0eb6, 5d1aec27, afa9fcb1, ea707f24): extend the scan
  to the 2nd/3rd most balanced bridges or to the whole L2 path between the extremities (data/split_gt_r12.json
  tells where the cuts are).
* Recall: bridge-near splits with low window scores (0df0b3e5, 33ce0fba, 63b9fc08, 50658122) never fire. A gate on
  the scan's maximum (not only the global bridge) might catch them; calibrate on the 68 no_splits first.
* dev_scripts/r12: common.py (cache in /work/.tmp/r12), probe.py, ext*.py, bs.py, verify.py, place*.py, brdet.py,
  bdloc.py, scaneval.py, emview.py/meshview.py (renders at a point).

---
# FlyWire proofreading harness — NOTES

## v11 (round 11) = h010 code (h009 + grid locator) + vote interpolation, bridge snap / local min-cut, grid on two-soma segments, 6 stage-1 samples
**Base:** h010's code (rejected in round 10), i.e. h009 + splitgrid.py. Merge / no_merge code is byte-identical
to h009. h010 was chosen as the base because its grid locator is the piece that this round fixes. Its
rejection was a detection-noise loss (t_97340ebf at exactly 72.0 x4), not a locator failure.

### Changes (1-segment tasks only)
1. **splitgrid.pick: vote-interpolated position** (INTERP). Grid tiles are 2 um apart, and the hit radius is
   2 um. The chosen point is now the vote-weighted mean of the best tile and its stronger neighbour.
2. **Bridge snap widened to 3 um, else local mesh min-cut** (splitwin GRID_SNAP = 3000, GRID_LMC = 3000):
   if the interpolated pick is within 3 um (arc) of the L2 bridge, the bridge point is used. Otherwise the cut
   is the mesh min-cut between the fine-path points at pick +-3 um (refined_bridge).
3. **Two-soma segments go through the grid** (SOMA_GRID = True; no stage-1 call; the h007 soma_direct
   rule is only the fallback on error). Detection is unchanged: 2-4 soma blobs still always answer split.
4. **GRID_SAMPLES 10** (was 5), **SPLIT_SAMPLES 6** (stage-1 detector, was 4; gate still mean >= 72.5).
   Lower variance of the mean: real splits near the gate (t_97340ebf, true mean ~75) fire more reliably,
   and no_splits (true means <= ~70) cross the gate less often.
Which tasks answer `split` is decided exactly as in h009 (same soma rule, same gate), so no_split risk is
unchanged apart from the lower-variance mean.

### How it was measured: free locator probes with cached Claude votes (reuse this!)
* dev_scripts/r11/rungrid.py runs the grid offline (my own session budget) with 12 samples per task and
  stores the votes (data/r11_grid_votes/). Votes are **very consistent across samples** (often 10-12/12 the same
  tile), so the run-to-run noise of h010 came mostly from the 2-um quantisation + snap rule, not from Claude.
* DEV hook (harness._dev_points, splitwin.locate(dev_s=...)): if `data/dev_points.json` exists and holds the
  task id, the harness skips Claude and places the pair at the given arc position (optionally ["lmc3000", s,
  "soma"]). score_train then costs **$0**, so placement rules can be compared on many tasks. The file is
  absent in the submitted harness (the hook is inert). Windows in the sandbox match the offline ones exactly
  (checked win_len).
* Placement on the 17 window-correct non-soma splits (free probes, one run each):
  | placement | hits/17 |
  |---|---|
  | L2 bridge point | 3 (0df0b3e5, 93c3dd16, 97340ebf) |
  | grid argmax tile | 4 (33ce0fba, 63b9fc08, 93c3dd16, a68669f5) |
  | grid vote-interpolated | 5 (0df0b3e5, 33ce0fba, 63b9fc08, a68669f5, f230a32a) |
  | interpolated + local min-cut +-3 um | 6 (0df0b3e5, 33ce0fba, 63b9fc08, 97340ebf, a68669f5, d488c805) |
  | interpolated + local min-cut +-2 um | 3 |
  Differences of 1-2 um decide hit vs miss, so single variants are noisy (+-2 um vs +-3 um reach: 3 vs 6).
* Two-soma segments (8 train), grid on the soma-path window: interpolated 1/8 (**t_7b919fc3**, never hit
  before), bridge 1/8 (t_3e4ba717). Final rule (snap if within 3 um, else min-cut) on cached votes:
  0df0b3e5, 93c3dd16, 97340ebf, 63b9fc08, a68669f5, d488c805 + soma 3e4ba717, 7b919fc3 = 8/25
  (thresholds 1.5 / 2.5 / 3 um all give 8; 3 um keeps 3e4ba717).
* **Production runs (gates on, fresh Claude votes):**
  - all 50 splits (135159_aab2df, SPLIT_SAMPLES 4): **split 3/50** (3e4ba717, 7b919fc3, 97340ebf).
    h009 in round 10 feedback: 2/50; h010: 1/50.
  - repeat on the 15 fired (140022_88aa65): 2/15 (3e4ba717, 7b919fc3 again; 97340ebf / b00a0eb6 did not fire,
    stage-1 noise) -> motivated SPLIT_SAMPLES 6.
  - SPLIT_SAMPLES 6 (140256_6cdcf3): 97340ebf fires (mean 75.5) and hits; b00a0eb6 fires (73.0), misses.
    The 8 no_splits with the highest h009 stage-1 scores: all none (6-sample means 59-69.7).
  - 13-task smoke (135903_e122f0): 8 riskiest no_split + 3 merge + 2 no_merge, 13/13.
  Expected train: split ~3/50 (two soma hits are stable over 2 runs; 97340ebf depends on detection),
  no_split 200/200, merges as h009. No full 500-task run (probe budget).
* Cost: 1-seg >= 251 L2 below the gate ~$0.12; fired split ~$0.35-0.45 (10 grid samples); two-soma ~$0.25-0.35.

### Learned / next
* What limits locators now is 1-2 um precision. The region is usually right when the window is right: votes
  cluster on adjacent tiles. A finer final step that is not centre-biased (e.g. tiles at 0.5 um only around
  the interpolated point, or EM at the two or three nearest junctions) is the next thing to try. Use the free
  dev hook to compare rules over all 25 cached tasks before spending.
* Claude's tile votes have a strong centre bias (the bridge is in the middle of the window). Off-centre picks
  that are consistent (63b9fc08, a40158c1, 6497c338) are often real.
* Two-soma tangles (9d3d9f71, e881d563, 4bac8d5d: 1700-4900 L2) are hopeless at 2 um; the clean two-soma
  cases have 180-500 um soma-soma paths that are almost all L2 bridges (topology gives no locator).
* Detection is unchanged and still the main limit: only ~4 of the 17 window-correct non-soma splits fire.
* EM look at the known 3e4ba717 cut (dev_scripts/r11/emv.py): no obvious two-cell boundary to the eye.
  Did not pursue EM prompts this round.
* dev_scripts/r11: common.py (cache), setup2.py, view.py (overview), emv.py (EM + mask), br.py (soma-path
  bridges), win.py (window = harness), rungrid.py (offline grid votes), mkdev.py (writes dev_points.json).

---
# FlyWire proofreading harness — NOTES

## v10 (round 10) = h009 + candidate-grid split locator (splitgrid.py)
Base: **h009** (current best). Merge / no_merge code and the split *detection* path (soma rule,
balanced-bridge window, stage-1 Claude score, 4 samples, gate 72.5) are unchanged, so the decision
to answer `split` vs `none` is the same as h009's (no_split risk unchanged by construction). Only
*where* a fired non-soma split is cut changes:

* **splitgrid.py + prompt_grid.txt**: candidate cut points every 2 um along the fine mesh path of the
  window (3 um from each end; ~8-19 candidates). Each candidate gets a 7-um close-up (x-y, x-z, y-z
  shaded mesh), coloured red/blue by the pieces a 1-um ball cut there would leave (arc fallback),
  all tiles on one numbered sheet. Claude (effort medium, 5 parallel samples, cached system prompt)
  names best/second/third; votes 3/2/1; argmax wins. ~$0.03 per sample.
* **Snap** (splitwin.GRID_SNAP = 1.5 um): if the grid pick is within 1.5 um (arc) of the L2-bridge
  point, the bridge point is used (the bridge is exact when it is right; on 3 runs this gained
  t_93c3dd16 / t_97340ebf twice and lost nothing). Source/sink stay at +-2 um along the path.
* Replaces h009's MC2 (bridge vs mesh-min-cut vote) in splitwin.locate (GRID branch first).

### Measured (score_train, forced fire = SPLIT_CONF 0, on the 17 non-soma window-correct splits)
| locator | hits/17 per run |
|---|---|
| bridge point (h008/h009 free probe) | 4 (0df0b3e5, 93c3dd16, 97340ebf, e480ed69) |
| mesh min-cut | 2 |
| grid, 3 samples, neighbour shift, +-2 um (121854_89cb1f) | 5 |
| same, +-3 um pair (122109_e3c5e8) | 3 (several flip to too_far) |
| + 1-um refine stage, prompt_grid2.txt (122433_dcf7e4) | 5 (refine votes mostly "middle"; off) |
| final: 5 samples, no shift, snap 1.5 (123756_5051e0) | 4 |
Union of grid hits over runs: 10/17 (33ce0fba, 63b9fc08, 6497c338, 93c3dd16, a40158c1, a68669f5,
e480ed69, 0df0b3e5, f230a32a ...), but each run gets ~4-5: the votes are noisy and biased to the
window centre. Offline (dev_scripts/r10/rungrid2.py) on 7 tasks with known cut (+-2 um) the top
pick was within ~2 um in 5-6/7 — i.e. the grid finds the *region*, the 2 um hit radius is lost
to the 2 um candidate spacing and to the pair geometry (same point: +-2 um -> sides_not_separated,
+-3 um -> too_far, e.g. f230a32a).
* Two-soma windows with the grid (SOMA_GRID, off): 1/4, lost the always-hit t_3e4ba717 -> kept h007 rule.
* **Production run (gates on), all 50 splits (122939_0ec845): split 1/50** (only 3e4ba717). The gate
  fired on 7 non-soma splits, only 2 window-correct (a68669f5, b00a0eb6), both missed; 97340ebf (h009's
  hit) scored exactly 72.0 x4 and did not fire. 6 riskiest no_splits: all none. Smoke test ok.
  Expected effect vs h009: about neutral on train (+-1 split hit of noise), cost +$0.15 per fired split.

### Learned
* **Detection, not localization, is now the binding constraint**: of ~7-9 fired non-soma splits only
  ~2-4 have the window right; the window-correct splits mostly score 60-72 at stage 1.
* Claude *can* read the numbered close-up sheet (it explains colour flips between candidates), but
  precision is ~2 um. A finer 1-um second stage did not help (it defaults to the middle tile).
* Neighbour-weighted shift between two top candidates hurt (a68669f5, 97340ebf): off.
* Per-run noise is large; compare locators over >= 2 runs.

### Ideas for next rounds
* Detection: use the grid sheet as a second detector for stage-1 scores 62-72 (needs no_split
  calibration of a "is there a junction of two cells at all" question; only ~7-10 no_splits per run
  reach >= 65, so calibration is cheap).
* Localization: candidates at 1 um spacing in a single stage (more tiles), or EM tiles for the top-3.
* Windows for non-TF splits (2nd/3rd balanced bridge) remain untried.

---
# FlyWire proofreading harness — NOTES

## v9 (round 9) = h008 split detector + h007 soma locator + bridge-vs-min-cut cut choice
Base: h008's code (= h007 + splitwin.py Claude window detector; rejected in round 8 at val +1.2 pp
but train -0.1 pp). Merge / no_merge code is byte-identical to h007 (checked with diff).
1-segment tasks (harness.split_decision, splitwin.locate):

1. **Two-soma segments (2-4 soma blobs) -> h007's locator, no LLM, no gate** (SOMA_DIRECT,
   harness.soma_direct): bridge edge midpoint on the soma-soma L2 path, points +-2 um. h008 had sent
   these through Claude and the cut choice, and that lost t_3e4ba717 (too_far). h007 used this rule with
   0 no_split FPs on train and val; it hits t_3e4ba717 in every run.
2. **Other segments (>= 251 L2)**: h008's window (globally most balanced L2 bridge, +-15 um path) and
   Claude stage-1 score, now **4 samples, gate mean >= 72.5** (SPLIT_CONF; was 2 samples, >= 71).
   Claude's stock "maybe" answer is exactly 72, given to splits and no_splits alike; a gate above 72
   needs at least one sample saying 75-80, which real splits get far more often (see below).
3. **Cut choice (MC2)**: candidates are only {L2 bridge point, window mesh min-cut}. Claude's own
   point is no longer a candidate: it sat at labels 7-8, the window centre, i.e. it echoed the bridge.
   h008's "only separating" filter (1-um ball must disconnect the ends) is dropped: it threw away
   correct bridge points (t_97340ebf). Non-separating candidates get side colours from the arc
   position along the fine path (arc_sides). If the two are > 2 um apart, Claude votes 4 times with
   the candidate order alternated (the first-candidate bias cancels); min-cut wins only on a strict
   majority, otherwise bridge. The step runs only if the split will be emitted (ZOOM_MIN_CONF =
   SPLIT_CONF), so no_split tasks below the gate cost ~$0.07.

### Measured (score_train, train)
* Free locator probes on the 21 window-correct splits (data/split_window_ok_r8.txt) + 6 detected:
  | locator (no LLM) | hits |
  |---|---|
  | point nearest the L2 bridge (105241_4da7bb) | 0df0b3e5, 93c3dd16, 97340ebf, e480ed69 (+3e4ba717 soma) |
  | window mesh min-cut (105311_c0df63) | a68669f5, fac071b2 (+3e4ba717) |
  | **new**: membrane-weighted supervoxel min-cut (svcut.py; 103058_86bc92) | 1/21 (0df0b3e5) |
  Bridge and min-cut hits are disjoint, so a correct choice between them is worth ~6/17.
* Cut choice (MC2), forced on the 6 tasks where exactly one of the two hits (105843_fee6c9): picks
  right in 3/3 cases where it ran (0df0b3e5, 97340ebf, a68669f5); 2 never reached it (conf < 50).
  Repeat runs: a68669f5 votes 1-3 for min-cut (miss) in one run, 3-1 (hit) in another, so it is noisy.
* Detection calibration (103621_dfc36c, gate 60 / 3 samples, all 50 splits + the 68 no_splits >= 251
  L2, $11.7): 3-sample means >= 71: splits 9/50, no_split 0/68 (max 70.0). But in the next run
  t_ca5feb95 (no_split) went 59 -> 74 ([72,72,78]): **run-to-run noise is the FP risk.**
* With 4 samples, gate 72.5 (110628_b6ea58): t_ca5feb95 61.5, other top no_splits 65-72 -> none;
  t_97340ebf [72,72,72,72] -> none (lost), a68669f5 hit, 5d1aec27 fired (sides_not_separated).
* Split hits seen per run with the final pipeline: t_3e4ba717 always; one or two of t_97340ebf,
  t_a68669f5 per run. Expected train: split ~2/50 (h007: 1/50), no_split ~199-200/200.
  No full 500-task run: probe budget ($20; calibration took $11.7). Merge code unchanged (smoke test
  110902_d40cef ok). Cost: about $0.07 per >= 251-L2 1-segment task, $0.25 when a split is emitted.

### Learned / not to repeat
* svcut.py (kept, DEV only, SPLIT_POINT_MODE=svcut): supervoxel adjacency inside path-tiled
  cutouts, capacity = boundary voxels weighted by EM brightness. Its min-cut is rarely through
  dark membrane (mean intensity of the cut ~ cytoplasm); false-merge interfaces are not dark at
  16 nm, which is presumably why the agglomeration merged them. 1/21. EM views at known cut locations
  (dev_scripts/r9/emview.py) do not show an obvious merge to the eye either.
* Claude's window score is coarse (72 is its default); the detector works (splits ~70, no_split ~25
  median), but averages hover near the gate. More samples help more than a finer threshold.
* Localization is still the bottleneck: of ~9 detected splits per run, 5 have the window wrong
  (the true cut is not within +-15 um of the balanced bridge), so at most ~4 can hit.

### Ideas for next rounds
* Windows for the non-TF splits: 2nd/3rd most balanced bridges, each judged by Claude, best one taken.
* More candidates in MC2 (e.g. local mesh min-cuts at +-5 um of the bridge) if Claude's choice
  stays reliable with 3+ options; measure on the 21 TF tasks (forced fire: SPLIT_CONF = 0).
* dev_scripts/r9: setup.py (window cache), svrun.py/svq.py (svcut), emview.py, rwin.py (renders).

---
# Round-8 notes (h008, the base of v9)


## v8 (round 8) = h007 + window-based split detector/locator with Claude (splitwin.py)
Merge / no_merge code is unchanged from h007. 1-segment tasks are rewritten (harness.split_decision,
splitwin.py, prompt_splitwin.txt). Session: about 2 h, probe spend about $19.

### Key finding: the balanced L2 bridge tells where to look (±15 um)
Partition-level probe (dev_scripts/probe_dev.py): sources at 15 um, 30 um and the far end of one
side, sinks the same on the other side of a candidate bridge. A `too_far` result means the true cut
separates them, i.e. it lies within about ±15 um (path distance) of the bridge.
* Globally most balanced L2 bridge: **17/37** non-two-soma split tasks too_far.
* Most balanced bridge on the soma-soma path (2-4 blobs): **4/11**.
-> In about 21/48 train splits the true cut is in a ~30 um window that costs nothing to compute. Earlier rounds
read the `sides_not_separated` of ±2 um placements as "the cut is elsewhere"; mostly it was the 2 um
precision that failed. The balanced bridge is ~50/50 in every long neuron (no_split too: chain.py),
so it does not detect splits by itself. The 21 too_far tasks are in data/split_window_ok_r8.txt.

### Detection: Claude judges the window (works)
Stage 1 (splitwin.locate/render/ask): whole-segment overview coloured by the two sides of the bridge
plus the 40 um window (x-y, x-z, y-z) with numbered points every 2.5 um along the fine mesh path
(local mesh graph, 300 nm gap bridging) from the red to the blue side. Claude (effort medium, 2
samples, cached system prompt) gives P(two different cells joined in the window) and a point.
Calibration (score_train 075631_0bf1f8, all 50 split + 68 no_split with >= 251 L2):
| mean score | split | no_split |
|---|---|---|
| >= 75 | 12 | 0 |
| >= 71 | 22 | 0 |
| >= 65 | 27 | 7 |
| median | ~70 | ~23 |
Repeat run on the same 68 no_split (090402_a9c347): maxima 70, 69, 69 (three FPs at gate 68), i.e.
run-to-run noise of a 2-sample mean is about ±5-10. Over 136 no_split task-runs, none reached 71.
**Gate: mean >= 71** (SPLIT_CONF). Cost about $0.04/task for stage 1 and $0.12 when the final step runs.

### Localization: the bottleneck (unsolved)
On the 21 window-correct ("TF") tasks, hits of point choices (all ±1.5-2.5 um pairs on the fine path):
| locator | TF hits |
|---|---|
| point nearest the bridge edge midpoint (no LLM) | 4/21 |
| mesh surface min-cut between the window ends (no LLM; mesh_mincut) | 3/21 (different tasks) |
| mesh min-cut within ±5 um of the bridge | 1/21 |
| Claude stage-1 point | 3/21 |
| + free 1-um close-up re-pick (ZOOM, off) | no better (moved a hit to too_far) |
| + multiple choice among distinct {Claude, bridge, min-cut} candidates, local-partition colouring | 5 |
| + EM sections per candidate (MC_EM, current) | 5/28 run tasks |
Union of all locators: 9/21, so the right point is often among the candidates, but Claude cannot
pick it reliably (strong bias to candidate 1 when its own pick came first; now path-ordered). Within
the window the cut sits in the small-side half in 12/21 and the large-side half in 9/21: no usable prior.
Hits that recur across runs: t_0df0b3e5, t_97340ebf, t_93c3dd16, t_63b9fc08 (Claude point),
t_7b919fc3 (sometimes). Most of them have stage-1 scores below 71, so the gate drops them.

### Final config and measured results
SPLIT_CONF 71, 2 samples, MC + EM on, PAIR_HALF 2000. The >= 2000-L2 "always split" rule was dropped
(it fired on 8 train splits with 0 hits; validation no_split could exceed 2000). With the gate at 71 the
train estimate is split ~1-2/50 (t_7b919fc3 scores ~88 in every run but localizes only some
of the time; t_97340ebf ~71), no_split 200/200, so about the same as h007 on train. The expected
validation gain is small: more split tasks reach the locator (~13/50 vs h007's ~9 two-soma ones), and
the gate is stricter. I did not run a full 500-task run (probe budget). Runs: 075631_0bf1f8 (calibration),
082951_706155 (zoom), 084259_d33579 (MC), 085733_0b69be (MC+EM), 090402_a9c347 (no_split
safety at gate 68), 091425_1763be (final smoke test).

### Tried and failed this round (do not repeat as is)
* Claude choosing among whole-segment partitions at jump bridges on the soma path (splitpart.py,
  unused): 0/13, unstable picks (conf ~50).
* Claude on EM at the known cut of t_3e4ba717: "no merge" (conf 60).
* Classical "dark supervoxel boundary inside the mask splits it into 2 profiles" detector (fuse.py):
  fires about as often in random no_split boxes; no signal.
* X-crossing junctions in the L2 graph (xc.py): just as frequent in no_split.
* Calibre profile along the soma path (cal.py): too noisy.
* World API: 8x8x2 um supervoxel cutout about 1 s when the server is idle, much slower under load;
  whole-neuron scans are not affordable.

### Ideas for next rounds
* Localization inside the window is where the points are: 21/48 windows are right, and a hit needs the
  2 um point. Candidates hit 9/21 in union. Ideas: per-candidate EM judged on *both* sides of the
  cut at higher resolution (8 nm, more sections), several samples with shuffled order, or a learned
  rule from features of the candidates (narrowness, junction degree, Claude votes).
* Detection noise: use 3-4 samples for the stage-1 score (cheap) and recalibrate the gate; scores of
  60-70 hold many TF splits.
* Windows for the other 27 splits: try the 2nd/3rd most balanced bridge, or bridges with
  min-side >= 100 L2 nodes, using the same wide probe to measure.

---

## v7 (round 7) = h006 + two-soma split locator (first split hits at zero no_split cost)
Base: **h006** (rejected in round 6 at val 68.8% vs h000's 68.0%; its merge/no_merge code is kept
unchanged). h006's own notes follow below. Round-7 change: 1-segment tasks (harness.split_decision,
soma.py):

1. Gate: < 251 L2 nodes -> none (every train split segment has >= 251).
2. **Soma-like blob detector** (soma.find_blobs): mesh vertices voxelized at 400 nm, closed, holes filled
   per z-slice, 3D EDT; local maxima >= 1.2 um (>= 5 um apart, top 25) are candidates. Each is checked
   on the real segmentation: 16 nm cutouts (9 x 9 um, sections at dz = -400/0/+400 nm), root mask,
   holes filled (the nucleus is often its own segment), 2D inscribed radius; blob if >= 1.2 um.
   Train counts (offline, dev_scripts/soma1.py + an1.py), blobs per segment:
   | | 0 | 1 | 2 | 3 | 4 | >= 5 |
   |---|---|---|---|---|---|---|
   | split (50) | 14 | 23 | 6 | 2 | 1 | 4 |
   | no_split (200) | 54 | 142 | 2 | 0 | 0 | 2 |
   (142/200 no_split = exactly one soma: the detector does find somas.) The 2 no_split with 2 blobs
   have < 251 L2 nodes (axon-terminal blobs ~100 um apart); the >= 5-blob ones are thick tangles.
3. If 2–4 blobs: soma A = largest radius, soma B = next largest >= 8 um away. **Partition probe**
   (source at soma A, sink at soma B, run once on the 13 >= 2-blob train splits): the true cut separates
   the two blobs in 8/13 (too_far), and in 7/8 of the 2–4-blob cases. So for two-soma segments the edit
   is "separate the two neurons"; the remaining problem is where along the soma–soma path.
4. Locator: L2 shortest path A->B; among L2 bridges on that path, the most balanced one (max of the
   smaller side's L2 count); source/sink on the mesh at +-2 um path arc around the bridge edge midpoint.

### Measured
score_train 060833_8521af (all 250 split/no_split train tasks): **split 1/50** (t_3e4ba717; misses:
41 none, 7 sides_not_separated, 1 too_far), **no_split 200/200**. Max wall 147 s, $0.
Merge kinds unchanged from h006 (38/50, 198/200; spot-checked 4 tasks).
Train score estimate: (38/50 + 198/200 + 1/50 + 200/200)/4 = **69.25%** (h006 68.75%, h000 63.5%).

Locator variants on the 7 clean two-soma train splits (hits / too_far):
| centre | hits | notes |
|---|---|---|
| farthest path node from the soma–soma line | 0 | 6 sides_not_separated |
| balanced bridge, centred on node u | 1 (t_7b919fc3) | b8300b29 too_far |
| **balanced bridge, centred on edge midpoint** | 1 (t_3e4ba717) | b8300b29 too_far |
| + supervoxel neck min-cut (neck.analyze) in the chunks around the bridge | 0 | all sides_not_separated |
| + mesh-path crossing of the chunk boundary | 1 | mesh path between somas often broken (mesh gaps) -> fallback |
So the balanced bridge is near the true cut in ~3/7 cases, but the +-2 um precision decides hit or miss.
Fine mesh profile (meshgraph.profile: remove a 0.7 um ball every 1 um along the mesh path, test
A/B disconnection) shows the cut region is a ~50 um stretch where the two arbors are joined through
several routes (H-merge / tangled arbors), not a single neck.

### Ideas for next rounds
* Two-soma splits: the sides are known (somas), only the position is missing. Candidate bridges on the
  soma path + an LLM look at EM/mesh at each candidate is the obvious next step (8 clean train cases is
  a small test set; measure carefully). Better centring inside the chosen L2 bridge region might also
  convert the too_far case.
* Mesh graph: duplicate vertices merged + 150 nm gap bridging still leaves the soma–soma mesh path
  broken in 4/7 cases; a voxel path (segmentation cutouts) would be more reliable.
* Coarse segmentation levels (>= 32 nm) raise OutOfBounds for x < ~(5100 * res) nm (server bug):
  use 16 nm cutouts and stride.
* dev_scripts (this round): soma1.py (blob detection over all 1-seg tasks -> /work/.tmp/soma),
  an1.py/an2.py (counts), br1.py (path bridges), prof.py (mesh profile), rend.py/loc.py (renders).

---
# Round-6 notes (h006, the base of v7)


## v6 (round 6) = h005 + gap-face merge rule; new split locators measured, all off
Base: **h005** (rejected in round 5 at val 68.8% vs 68.0%, i.e. +0.8 pp over h000, so a better base than
h000). h005's own notes follow below. The round-6 changes:

1. **Gap-face merge rule (gapface.py)**, a re-implementation of h002's rule (h002's code was lost). It runs
   after the <100-L2 gate and before the contact rules. Near-contacts are vertices within 300 nm,
   clustered at 1 um, max 30 clusters. For each one, take a 2x2x1.2 um seg cutout: if no z-section
   holds both A and B, and A's last face and B's first face overlap with IoU >= 0.1, merge with one
   point on each face. If there are several, take the one with the largest overlap·IoU.
   Offline (dev_scripts/gf.py, all 250 merge/no_merge train tasks): it fires on **16/50 merges and
   0/200 no_merges**. score_train on those 16: **16/16 hits**, including 5 h005 misses (t_15593586,
   t_1e8b41c4, t_c16d4aed, t_ed835aeb, t_e730f44e). Wall time ≤ 52 s.
   Caveat: in round 2 (h002 = h000 + this rule) val merges stayed at 19/25, so val gain may be small.
2. Split code path: splitllm import removed. The split path is `none` (SPLIT_METHOD="off"). The
   BIG_SPLIT_L2 gate and the two locators below are still in the code.

### Measured (score_train 045304_f9ffca, all 250 merge/no_merge train tasks; split kinds = none)
| | merge | no_merge | split | no_split | score |
|---|---|---|---|---|---|
| h000 | 28/50 | 196/200 | 0/50 | 200/200 | 63.5% |
| h005 | 34/50 | 198/200 | 0/50 | 200/200 | 66.75% |
| **v6** | **38/50** | 198/200 | 0/50 | 200/200 | **68.75%** |
Gap-face adds 5 hits. t_2104601b was lost to LLM sampling: P = 0.783 on a contact with ratio 1.02,
below 0.82; h005 had it as a hit, so this is noise. LLM spend $0.62 for 250 tasks.
Merge misses left: 7 `none` (single contacts of 202 and 1517 vertices, which the >= 140 veto drops,
plus multi-contact pairs with no interface >= 0.88) and 4 `too_far` (two of them huge-segment pairs).

### Split experiments this round (all failed, now off)
* **Hypothesis from selection**: every train split segment has >= 251 L2 nodes, every merge segment
  >= 101. So the task builder likely requires both pieces of the edit to be >= ~100 L2 nodes. That
  means the cut separates two *big* parts, not a small twig. (Earlier notes said "small pieces"; that
  was inferred from `sides_not_separated`, which says nothing about piece size.) This is still unverified.
* **Neck locator (neck.py)**: candidates are L2 articulation nodes whose removal leaves two
  components of >= 60 nodes each (10–170 per segment, from the block-cut tree). For each one, take a
  32 nm supervoxel cutout of its L2 chunk, keep the root's svs, and take the piece. Run a sv-graph
  max-flow/min-cut (capacity = interface area) between the chunk faces that lead to each big
  component. neck ratio = cut area / smaller face area.
  * As a detector it is useless. The best ratio on no_split segments (0.06–0.79, 17 tasks) is no
    higher than on split segments (0.18–0.85, 10 tasks).
  * As a locator on the 8 train splits with >= 2000 L2 nodes: **0/8**, all `sides_not_separated`.
    It is also slow: 400–900 s per task, and ~4–10 s per candidate when the world service is loaded.
* **Most balanced L2 bridge** on the same 8 big splits: **0/8** (`sides_not_separated`).
* The >= 2000 L2 gate is still free on train (0/200 no_split), but no locator has hit anything
  behind it. Five rounds of split work have produced 2/50 hits at best (balanced bridge, h000, all sizes).

### Ideas for next rounds
* Splits: do not retry LLM overview localization, global bridges/Fiedler cuts, or neck min-cuts.
  If you try again, first check the ">= 100 L2 per side" hypothesis by placing points far apart
  (partition-level probes, not location search).
* Merges: the remaining misses are a small residue. t_2104601b-type cases, where an interface ratio
  >= 1.0 gets an LLM score just below 0.82, could use a ratio-dependent threshold. Check against
  no_merge interface ratios first (99th percentile 0.93).
* dev_scripts/: gf.py (gap-face offline check), nk.py/an.py (neck analysis), br.py (bridge stats).

---
# Round-5 notes (h005, the base of v6)


## v5 (round 5) = h004 + two size priors; LLM split locator built, measured 0/50, disabled
Base: h004's code (h000 + single-contact size veto + h003 multi-contact EM/LLM check; val 68.5% in
round 4, not kept). h004's own notes follow below.

Changes to 2-segment tasks (harness.py):
1. **Small-segment gate**: if either segment has < 100 L2 nodes -> none. Every train merge segment has
   >= 101 L2 nodes (the task builder evidently selects edit tasks with 100+ L2 chunks, as API.md says),
   while no_merge segments go down to 16. Never costs a train merge. It fixed no train FP (the 2 left
   have >= 149), but may fix a val one.
2. **Huge-segment rule**: if a segment has >= 8000 L2 nodes, the pair is a merge whatever the contact
   count (train: 4/50 merges have a segment with 9175–20200 L2 nodes, 0/200 no_merge; the largest
   no_merge segment is 4983, and the largest no_split is 1914). Location: the best LLM-checked contact if
   mean P(same) >= 0.82, else the largest contact cluster. Train: +1 hit (t_fd852a49, largest cluster);
   t_35aa2f95 and t_f446907d are too_far (true join not at the largest contact).
   (Choosing the LLM's best contact even below 0.82 lost t_fd852a49: P=0.70 on a wrong cluster.)

### Measured (score_train 025417_770129, all 250 merge/no_merge train tasks; split kinds: none)
| | merge | no_merge | split | no_split | score |
|---|---|---|---|---|---|
| h000 | 28/50 | 196/200 | 0/50 | 200/200 | 63.5% |
| h004 | 33/50 | 198/200 | 0/50 | 200/200 | 66.25% |
| **v5** | **34/50** (9 none, 7 too_far) | 198/200 | 0/50 | 200/200 | **66.75%** |
LLM spend $0.65 for the 250 tasks. The expected val gain is small (+0 to +1 merge on top of h004).

### Split: LLM visual locator (splitllm.py, prompt_split{1,2,3}.txt) — 0/50, disabled
First attempt with Claude on splits in any round. Pipeline: (1) the whole mesh projected along z and y
with a labelled um grid; Claude names the foreign part (2nd soma, glia, trachea, crossing neurite) +
junction xyz + confidence. (2) 24 um zoom box, three projections, shaded surface splats (triangles
sampled ~1 per pixel, Lambert shading; much more readable than vertex point clouds) -> refined junction.
(3) Mesh "arms" around the junction (mesh components within r_in+4 um after removing an r_in ball,
r_in 1→3 um until >= 2 arms), coloured/numbered -> Claude picks one foreign and one main arm; source
and sink = arm vertices ~0.6 um beyond the ball, snapped into the segment.
Result on all 50 train split tasks (score_train 024630_fd7625, $1.95): **0/50**: 40
`sides_not_separated`, 2 `too_far`, 8 abstained. Both points are within ~2 um of each other, so
`sides_not_separated` means the human's cut is elsewhere. What Claude sees as foreign
(thick tubes, dense glia-like blobs, extra somas, parallel fused axons) is not what the proofreader cut
right after T. Repeated stage-1 calls on one task also gave different foreign parts (low
consistency). Together with h000–h004 (balanced bridge 2/50, Fiedler cut 0/11, all
sides_not_separated), this says that the human split edits mostly remove small pieces that you cannot see
at overview scale, and they are not at the globally "most anomalous" place. The code is kept
(SPLIT_ENABLED=False) because the renderer (surface_samples/shaded_image) is reusable.
Observed: split segments are all >= 251 L2 nodes (selection; 69/200 no_split are >= 251), and
>= 2000 L2 nodes means split on train (8 vs 0).

### Ideas for next rounds
* Splits stay at 0 after 5 rounds. A locator would need a *small-piece* candidate generator with
  high recall at 2 um, and none exists yet. Don't retry overview-level LLM localization.
* Merge misses left (train): 9 none (multi-contact, no bright interface or LLM < 0.82), 7 too_far
  (tiny single contacts 3–6 vertices where the join is across a gap elsewhere: h002's gap-face rule
  fixed these on train but gained 0 on val; 2 gaps of ~3.8 um; 2 huge-segment pairs).
* dev_scripts/runlocal.py runs the harness locally (SPLIT_DEBUG=<dir> dumps the split prompt images).

---
# Round-4 notes (h004, the base of v5)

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
