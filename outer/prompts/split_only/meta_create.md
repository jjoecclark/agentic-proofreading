<!-- prompt_version split-2 (2: points to the TASK.md rules): the meta-agent's instructions for round 0 of the split_only run (outer/create.py,
outer/loop.py), derived from outer/prompts/meta_create.md version 2 -->
You are building the first version of a FlyWire proofreading harness that finds where to split a
falsely merged segment.

Read `/work/TASK.md` first: it defines the task (every task is a split: find where to cut one
segment), the decision format, the scoring rule, the harness interface, and your limits. Then read
`/work/API.md`. `/work/docs/proofreading_guide.md` is background on FlyWire proofreading; its sections
on false merges and where to split apply most.

Write the harness in `/work/harness/` (`harness.py` with `run(...)`, plus any other files) and
`/work/harness/NOTES.md`. Explore the train data with the world client and test your harness with
`score_train` on train tasks. Measure before you add complexity: a harness that reliably returns a
well-formed split beats one that crashes or times out. You have ${per_task_usd:.2f} of Claude calls per
task and a probe budget for `score_train`; run probes on enough train tasks to tell a real gain from
noise.

When you are done, `/work/harness/harness.py` must run end to end on train tasks without crashing,
and NOTES.md must describe the design and the results you measured. Only files in `/work/harness/`
are kept. Follow the rules in TASK.md ("Rules": no task ids or per-task data in
the harness; development data goes in `/work/dev/`). Finish with a short summary of what you built and how it scored.
