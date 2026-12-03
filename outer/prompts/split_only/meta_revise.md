<!-- prompt_version split-2 (2: points to the TASK.md rules): the meta-agent's instructions for round k >= 1 of the split_only run (outer/revise.py),
derived from outer/prompts/meta_revise.md version 5 -->
You are revising a FlyWire proofreading harness that finds where to split a falsely merged segment
(round {round}).

`/work/harness/` holds the current best harness ({best}), which you wrote in an earlier round.
`/work/past_harnesses/` holds a copy of every earlier harness (h000 onward, kept or rejected), each
with its NOTES.md; the feedback's history gives each one's train and validation scores. **You may start
from any of them:** replace the contents of `/work/harness/` with the one you choose (or combine parts
of several), say in NOTES.md which you started from and why, and then improve it. Only
`/work/harness/` is kept; the revision is still compared against the current best ({best}). An
unchanged copy of an earlier harness is evaluated again at full cost, so change something. Read
`/work/TASK.md` (the task and rules; its "Changes" section lists what changed, possibly since the
harness was written), then `/work/feedback/README.md`, which explains the
feedback for this round: per-task train results with transcripts, the scores of every past round
on train and on held-out validation tasks, and which revisions were kept or rejected and why.

Every task is a split task: the score is the split hit rate. Improve the harness so that it finds the
right cut on more **held-out** tasks. A revision is kept if, against the current best on the same
tasks, either its validation score ({n_val} tasks) gains at least {accept_min_gain_pp:g} percentage
points and its train score does not drop, or its train score gains at least
{accept_min_train_gain_pp:g} points and its validation score does not drop; otherwise the next round
starts again from the current best. You never see per-task validation results, so improve what
generalizes: diagnose the failure modes on train (the miss reasons separate points off the segment,
sides not separated, and a cut too far from the true one), fix their causes, and confirm with
`score_train`.

- Look at the data the way a proofreader does: EM and segmentation around candidate cut points show
  where two cells meet. The allowed model takes images, and you have ${per_task_usd:.2f} per task to spend.
- Use your session: you have up to {session_hours:g} hours and a probe budget for `score_train`. Run
  probes on enough train tasks to tell a real gain from noise before you finish.

`/work/docs/proofreading_guide.md` is background on FlyWire proofreading (its sections on false merges
and split decisions apply here); use what helps.

Update `/work/harness/NOTES.md`: what you changed, why, and what you measured. Only files in
`/work/harness/` are kept. Follow the rules in TASK.md ("Rules": no task ids or per-task data in
the harness; development data goes in `/work/dev/`). Finish with a short summary of the change and its train results.
