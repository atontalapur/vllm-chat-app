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

## How the api follows

The api reads the newest `promotions` row in the background every
`ACTIVE_ADAPTER_REFRESH_S` seconds (5 in compose) and puts that name in the `model` field of
each upstream request. No request waits on the database. If the lookup fails the last
answer is kept. The api's role can read the registry tables (migration 0008) and still
cannot read `traces`.

If the registry names an adapter that vLLM does not have, the request is answered by the
base model and `active_model_fallbacks_total` goes up. That is the state after a vLLM
restart, until the adapter is loaded again.

Each trace records the model name that answered it.

| Metric | Means |
|---|---|
| `active_model_info{model}` | What the api is sending upstream. One series at 1 |
| `registry_read_failures_total{reader}` | Registry lookups that failed |
| `active_model_fallbacks_total` | Requests the base model answered because the adapter was not loaded |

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

### The api following along

Same stack, api running with a 2 second refresh. The local upstream cannot serve an adapter
name, which makes it a fair test of the fallback:

```
1. serving the base model
    active_model_info{model="llama3.1:latest"} 1.0
    chat status 200
2. make rollback            (back to the adapter)
    active_model_info{model="ad-20261210T213016Z-41eb1f2f"} 1.0
3. a chat while the upstream does not have that adapter
    chat status 200
    active_model_fallbacks_total 1.0
4. make rollback            (base model again)
    active_model_info{model="llama3.1:latest"} 1.0
```

The api container was not restarted between any of these.

## On the real server

Run on the RTX 3090 on 2026-12-14 against vLLM 0.28.0, with a gate decision inserted by
hand as a fixture, because the gate had rejected the adapter:

```
$ make promote
"promoted": true, "serving": "ad-20261215T021135Z-2967cef2", "previous": "base model", "gate_decision": 2
  took 3.8s

$ make promote
"promoted": false, "reason": "decision 2 was already acted on"

$ make rollback
"rolled_back": true, "serving": "base model", "previous": "ad-20261215T021135Z-2967cef2"
  took 3.8s

$ make rollback
"rolled_back": true, "serving": "ad-20261215T021135Z-2967cef2", "previous": "base model"
  chat status 200
  active_model_info{model="ad-20261215T021135Z-2967cef2"} 1.0
  active_model_fallbacks_total 0.0
  newest trace model: ad-20261215T021135Z-2967cef2

$ make rollback
"rolled_back": true, "serving": "base model", "previous": "ad-20261215T021135Z-2967cef2"
  chat status 200
  active_model_info{model="Qwen/Qwen2.5-7B-Instruct"} 1.0
  newest trace model: Qwen/Qwen2.5-7B-Instruct
```

Neither vLLM nor the api was restarted.
