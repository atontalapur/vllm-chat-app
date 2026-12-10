# Serve

Stage 5 of the loop. Changes which adapter answers requests, with no restart.

```
make promote     serve the adapter the gate just passed
make rollback    serve what was served before
make serving     say what is served, and load it if the server lost it
```

| File | Does |
|---|---|
| `lora.py` | Load and unload adapters in the running vLLM. Standard library |
| `promote.py` | Promote, rollback and sync, as rows in `promotions` |

## How it works

vLLM serves every loaded adapter under its own name beside the base model. What is served
to users is the newest row of the `promotions` table. Changing it is one INSERT, plus a load
call if the server does not have the adapter yet.

**Promote** acts on the newest gate decision, and only if all of these hold:

- it says `promote`
- no promotion has used it already
- it was not a rehearsal

The adapter is loaded first and the row written second. If the server refuses the adapter,
nothing is recorded and the old one keeps serving.

**Rollback** writes a row pointing back at what the current row replaced: the previous
adapter, or the base model. It needs no gate decision. The adapter being left stays loaded,
so a second rollback returns to it.

Two adapters stay loaded: the served one and the rollback target (`--max-loras=2`). Older
ones are unloaded from the server. Their files and registry rows are never deleted.

## After a restart

Adapters loaded at runtime are gone when vLLM restarts. `make serving` loads the served one
again. The training handoff does this itself before it reports serving as restored. After
any other restart, run it by hand.

## Rehearsal on a laptop

`SERVE_LOAD=off`, set by the local overlay, skips the calls to the server and keeps the
registry. From the run on 2026-12-10, continuing from the gate rehearsal (one rejected
decision), then with a promote decision inserted by hand as a fixture:

```
$ LOCAL=1 make promote
"promoted": false, "reason": "the gate rejected ad-20261210T213016Z-41eb1f2f: ...", "serving": "base model"

$ LOCAL=1 make promote          # after the fixture decision
"promoted": true, "serving": "ad-20261210T213016Z-41eb1f2f", "previous": "base model", "gate_decision": 2

$ LOCAL=1 make promote
"promoted": false, "reason": "decision 2 was already acted on"

$ LOCAL=1 make rollback
"rolled_back": true, "serving": "base model", "previous": "ad-20261210T213016Z-41eb1f2f"

 id |   kind   |           serving            |           previous           | gate_decision
----+----------+------------------------------+------------------------------+---------------
  1 | promote  | ad-20261210T213016Z-41eb1f2f | base model                   |             2
  2 | rollback | base model                   | ad-20261210T213016Z-41eb1f2f |
```

## Not yet measured

Promote and rollback against the real server: that the adapter answers under its name, that
rollback changes the answers back, and how long each takes.
