# Project instructions

Decisions the owner has made for this repo. Follow them without asking again. If one looks
wrong, say so and wait for an answer before going against it.

## Ask first

- Spending money. Before a GPU rental, give the offer, the hourly price and the expected total.
  The owner rents the box and pastes the SSH command.
- Adding a service, or changing the config of a live box.
- Deleting datasets, adapters or anything under `data/`. It is git-ignored, and the copy on the
  laptop may be the only one.
- Promoting an adapter because of rescored results. Rescoring never changes the registry.

## GPU boxes

**Shut the box down when the work is done, without being asked.** Billing continues until then.

1. Copy the results to the laptop and compare checksums with the box.
2. Destroy the instance through Vast's API with the box's own `CONTAINER_ID` and
   `CONTAINER_API_KEY`, both in `/etc/environment`. The key only works for that instance. Keep
   it out of logs and off the command line.
3. Confirm the box is gone, then tell the owner. If that fails, say it is still billing.

Never destroy a box that holds the only copy of a result. If the copy cannot be verified, stop
the box instead, which ends GPU billing but not storage, and say so.

When work starts, also set a time limit on the box that stops it, in case the session is lost.
For unattended runs use `scripts/run-then-stop.sh` (`docs/commands.md`, section 7).

What to rent: one RTX 3090 or better with 24 GB, verified, on-demand, an Ubuntu 22.04 **VM** and
not a container, 80 GB of disk, Max CUDA 12.9 or higher. Setup is in `docs/gpu-box-runbook.md`.

## Git

- One story per branch and PR. Commit, push and open the PR without asking, then carry on.
- Never push to `main` and never merge a PR. The owner merges, by squash.
- Run `make lint` and `make test` first. Run `make test` in the foreground: a background shell
  ignores Ctrl-C, which fails `test_ctrl_c_cancels_the_stop`.
- Conventional Commits. No AI attribution, co-author trailers or session links in commits or PRs.

## Bugs

Find the cause, offer options with a recommendation, and wait for a choice before fixing.

## Evaluation and the gate

- The judge is the base model, pinned by name, for every adapter.
- The judge never sees the reference answer. It quotes the response, and code checks the quote
  (`pipeline/eval/rubric-v2.md`).
- Never edit an eval set or a rubric that has been scored against. Make a new version and keep
  the old one.
- Set training settings and gate limits before a run, not after seeing its result.
- Scores from the laptop's compressed judge are provisional. Confirm them with the real judge on
  a GPU before acting on them.
- Leave recorded results as they were. Put a correction next to them.
- The target set is `worldcup-v2`, facts that are never trained on. The owner had a model check
  it. It may drop by 0.03 against the served adapter and
  by 0.05 against the base model, both set before run 4; regression may drop by 0.05. Never pick
  its questions by how a model scores on them.

## Writing

No emojis and no em dashes. Short, plain sentences. State what was not tested.

## Skill routing

When the user's request matches an available skill, invoke it via the Skill tool. When in doubt, invoke the skill.

Key routing rules:
- Product ideas/brainstorming → invoke /office-hours
- Strategy/scope → invoke /plan-ceo-review
- Architecture → invoke /plan-eng-review
- Design system/plan review → invoke /design-consultation or /plan-design-review
- Full review pipeline → invoke /autoplan
- Bugs/errors → invoke /investigate
- QA/testing site behavior → invoke /qa or /qa-only
- Code review/diff check → invoke /review
- Visual polish → invoke /design-review
- Ship/deploy/PR → invoke /ship or /land-and-deploy
- Save progress → invoke /context-save
- Resume context → invoke /context-restore
- Author a backlog-ready spec/issue → invoke /spec
