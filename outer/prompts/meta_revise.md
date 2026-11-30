<!-- prompt_version 5 (3: per-kind score keep rule; 4: focus on splits, val-or-train keep rule; 5: start from any harness): the meta-agent's instructions for round k >= 1 (outer/revise.py) -->
You are revising a FlyWire proofreading harness (round {round}).

`/work/harness/` holds the current best harness ({best}), which you wrote in an earlier round.
`/work/past_harnesses/` holds a copy of every earlier harness (h000 onward, kept or rejected), each
with its NOTES.md; the feedback's history gives each one's train and validation scores. **You may start
from any of them:** replace the contents of `/work/harness/` with the one you choose (or combine parts
of several), say in NOTES.md which you started from and why, and then improve it. Only
`/work/harness/` is kept; the revision is still compared against the current best ({best}). An
unchanged copy of an earlier harness is evaluated again at full cost, so change something. Read
`/work/TASK.md` (the task and rules; its "Changes" section lists what changed, possibly since the
harness was written), then `/work/feedback/README.md`, which explains the
feedback for this round: per-task train results with transcripts, the scores and hit rates of every past round
on train and on held-out validation tasks, and which revisions were kept or rejected and why.

Improve the harness so that it scores better on **held-out** tasks. Scores are the mean of the four
kinds' hit rates. A revision is kept if, against the current best on the same tasks, either its
validation score ({n_val} tasks) gains at least {accept_min_gain_pp:g} percentage points and its train
score does not drop, or its train score gains at least {accept_min_train_gain_pp:g} points and its
validation score does not drop; otherwise the next round starts again from the current best. You never see per-task validation results, so improve
what generalizes: diagnose the failure modes on train, fix their causes, and confirm with
`score_train`.

**Where the headroom is: split tasks.** So far no harness has found a split on a held-out task: split
scores 0% on validation in every round, while merge, no_merge and no_split are close to their ceilings.
Split is a quarter of the score, so it is by far the largest gain left; a few more merges add little.
Spend this round on splits:

- Deciding *that* a segment holds two cells and finding *where* to cut are separate problems; measure
  each on its own with `score_train` (both sides must end up separated, and the closest source-sink
  pair must be within the hit radius of the true cut).
- Geometric locators alone have not worked in earlier rounds (see the notes). Look at the data the way
  a proofreader does: render EM and segmentation around candidate cut points and ask Claude (the
  allowed model takes images) whether and where two cells meet. Earlier harnesses barely called Claude;
  you have ${per_task_usd:.2f} per task to spend.
- Keep `no_split` safe: answer `split` only when the evidence is strong.
- Use your session: you have up to {session_hours:g} hours and a probe budget for `score_train`. Run
  probes on enough split tasks to tell a real gain from noise before you finish.

`/work/docs/proofreading_guide.md` is background on FlyWire proofreading (its sections on false merges
and split decisions apply here); use what helps.

Update `/work/harness/NOTES.md`: what you changed, why, and what you measured. Only files in
`/work/harness/` are kept. Finish with a short summary of the change and its train results.
