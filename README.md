# HAL Action Guidance — population context (v2)
This is an experimental source overlay for the exact supplied HAL_Action_Guidance_Source.zip. It contains the previous soft action guidance implementation plus the population-context revision. It is not a complete standalone PufferLib repository.

## Install: choose ONE path
- On the original source (before applying HAL Action Guidance v1): use HAL_Action_Guidance_Population.patch.
- If the previous HAL_Action_Guidance.zip has already been applied: use HAL_Population_Upgrade.patch instead.
- Alternatively extract/copy the source overlay paths from this ZIP over the original repository; do not also apply a patch. Back up tracked and untracked changes first.
From ~/pufferlib:
```bash
git apply --check ~/Downloads/HAL_Action_Guidance_Population.patch
git apply ~/Downloads/HAL_Action_Guidance_Population.patch
```
Adjust the path for WSL (e.g. /mnt/c/Users/USERNAME/Downloads/...). Use the incremental patch filename in both commands if upgrading v1. Rebuild the NMMO3 extension using your repository's build procedure (build.sh/setup.py were not in the supplied source). Restart Python.

## Context semantics
* No Player 0 reference: active nmmo3_strategy_step(env) and population_context.h replace the previous reference-player context. strategy_context.c is the old inactive implementation and remains untouched.
* Each strategy-enabled MMO registers one heap-owned slot, safe across the vector environment's initial realloc. Only its own worker scans mutable state, at configurable local intervals (NMMO3_STRATEGY_INTERVAL, default 500). Snapshots are shared under the existing atomic lock.
* A request launches only when every registered environment in the process has published fresh data since the last request; there is at most one in-flight provider request per process. Fast environments can publish several snapshots; latest state replaces old state while fresh interval events and agent-step counts accumulate. No per-agent LLM requests and no extra provider requests per world. Multi-process/GPU workers remain independent. Multiple unrelated NMMO3 vectors in the same process would share the registry; use separate processes for independent experiments.
* Recent events: nine signed fresh event sums divided by total agent-steps contributed (including dead-agent slots). Hooks record actual new events at their existing assignment sites, not stale reward_struct values on dead/respawned agents. Death uses the existing step event -1. Equipment unequips count negatively. Zero-weight reward events have zero magnitude. recent_base_return is the seven original channels' fresh event rate (not episode return nor shaped training reward). Published sums are consumed on request launch, not after the response. A failed launch drops that request's inputs. Partial intervals not yet published are retained for the next request.
* State: population-weighted average health, minimum health, fraction below 60%, average combat/profession, attack/defense and gold; local enemy/resource counts summed across live agent views (can double count). Snapshot min/max ticks indicate possible asynchronous sampling.
* Pioneer: fresh new-tile event rate across all agents, visited currently passable tiles, passable tiles and tile-weighted coverage. Existing shared counts persist across world resets; this is coverage of retained visit counts on the current passable map, not unique per-agent coverage or a fresh episode measure. No changes to walking/running bias rules or game mechanics.
* LLM response schema remains objective, reward_preferences (nine keys), horizon (1–720). Input prompt/schema are updated, no backend-specific provider changes. Existing strategy flags and beta/reward strength controls remain.

## Lifetime
Every successful response increments a process-local generation. Each environment adopts it on its next completed local tick and sets its own countdown to the returned horizon; then it decrements once per local action transition. One fast environment cannot expire others. Expired generation is never re-adopted. Failure invalidates shared guidance; each environment switches to zero action bias and the prior survival-only reward fallback on its next strategy step. Full reset clears the local pending context and invalidates that environment's currently adopted generation without clearing others; a later successful response may still have been requested before that reset. Existing async requests are not cancelled merely because a world resets. Shared requests are only collected by the launching environment's worker. Existing provider timeout behavior is retained; a stalled worker can delay new shared requests. Child collection drains final pipe bytes after exit. New guidance is prepared after the current transition, used for the next action distribution and associated reward shaping. 

## Run modes (unchanged)
Baseline: original puffer train nmmo3 ... (no LLM flags). No population registrations or context updates, no action guidance, no new RNG draws, no changes to baseline reward arithmetic or observation layout.
Reward-only: NMMO3_ACTION_GUIDANCE_BETA=0 puffer train nmmo3 ... --gpt-strategy
Action-only: NMMO3_HAL_STRENGTH=0 NMMO3_ACTION_GUIDANCE_BETA=0.5 puffer train nmmo3 ... --gpt-strategy
Full: NMMO3_HAL_STRENGTH=0.2 NMMO3_ACTION_GUIDANCE_BETA=0.5 puffer train nmmo3 ... --gpt-strategy
Replace ... with your normal arguments. Existing Gemini/Ollama flags use the same runtime. All 26 actions, observation shape and MMONet architecture are preserved. Per-agent soft biases remain separate from masks and are stored/reused in PPO. CUDA/PyTorch files are unchanged from the previous HAL patch.

## Tests
Run `python3 tests/run_population_tests.py` from repository root. Requires C compiler and Python 3.10+ only. Tests compile production context/runtime against mock world structs; check all nine channels, population weighting, nonzero-player dependence, cross-world freshness, interval accumulation, coverage/passable mask, pioneer action bias, zero/expired/failure fallback, per-world expiry, reset and cleanup. A local mock provider goes through the real Python bridge and response parser, verifies one request includes two worlds, and verifies sharing the returned generation. Python syntax checks also passed. These tests do NOT compile the full MMO, CUDA, native vector environment or run a live provider.

## Remaining validation
No NVCC or Raylib development headers here; rebuild and run short baseline and guided smoke tests locally. Exact seed-by-seed baseline equivalence, CUDA graphs, PPO old/new log-probabilities, live W&B and long-run performance remain unverified. Prior guidance metrics remain available: guidance_active_fraction, guidance_selected_fraction, guidance_mean_abs_bias. Compare fixed-reward evaluation across seeds. The existing heuristic limitations (adjacent resource/pioneer targeting, no explicit weapon/tool switching, fixed suggested sale price, standalone renderer not integrated) remain. Do not start a billion-step run until regression checks pass.
