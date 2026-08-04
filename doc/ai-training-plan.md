# Training a learned AI for Hedgewars

Goal: train a model that plays Hedgewars at the strategic level — weapon
selection, positioning, target choice, turn economy — while all *aiming* is
delegated to a classical shot solver that simulates candidate shots against the
real engine physics, the same way the built-in AI works.

## Division of labor

The model never learns ballistics. The split is:

| Layer | Mechanism | Learned? |
|---|---|---|
| Aiming (angle/power/timer for a chosen weapon+target) | shot solver simulating real physics | no |
| Movement execution (walk/jump path to a waypoint) | pathfinder over simulated steps | no |
| Weapon choice, target choice, waypoint choice, skip/utility decisions | policy network | **yes** |
| Long-horizon strategy (who to focus, when to retreat, turn economy) | policy + value network via RL | **yes** |

This is exactly the decomposition the in-repo Rust AI rewrite is already built
around, which is why we build on it rather than beside it.

## What the repo already provides

`uAI2.pas` + `rust/lib-hwengine-future/src/ai_state/` form a working
engine↔Rust bridge:

- Engine calls `create_ai(gameField)` — Rust gets a reference to the real
  terrain/collision world (`game_field.rs`), not a copy or reimplementation.
- Engine pushes team hogs + per-hog ammo counts and the target list
  (`ai_add_team_hedgehog`, `ai_add_target` — fed from `uAIMisc.FillTargets`).
- `ai_think()` plans; `ai_get_action()` returns newline-separated engine
  commands executed via `ParseCommand` (identical to keystrokes — no cheating
  possible).
- `ai_state/attack_tests.rs` simulates shots with the engine's own fixed-point
  numerics (`fpnum.rs`): bazooka implemented, grenade scaffolded.
- `ai_state/waypoint.rs` + `collision.rs`: Dijkstra over simulated
  walk/long-jump steps to enumerate reachable positions — scaffolded,
  currently commented out.

The old Pascal AI (`uAIAmmoTests.pas`) has ~35 per-weapon Test functions we can
port from (its physics is a simplified copy, so port the *search strategy*,
recompute against real physics).

Also relevant: the engine is driven entirely through a local TCP IPC protocol
(`uIO.pas`, `--port`; the Qt frontend is just a client), runs headless and
unpaced with `--stats-only` (a full game simulates in ~1s on this machine,
before any optimization), and is lockstep-deterministic given a seed.

## Architecture

### Environment: turn-level gym over the engine process

A Python driver speaks the engine's IPC protocol as a "fake frontend":

1. `reset(seed, scheme, map, teams)` → spawn `hwengine --port N --stats-only`
   (patched: no sound/video, no wall-clock pacing), send game config exactly as
   the frontend does, opponent teams marked as built-in AI or as
   externally-driven.
2. Engine runs until the controlled team's turn starts, then pauses awaiting
   input (turn-based games do this naturally — the engine blocks on hog input).
3. **New engine addition**: a state-dump IPC message returning JSON — all
   gears (hogs/mines/barrels/crates with positions, health, team), ammo
   stores, wind, turn/sudden-death clocks, water level — plus a downsampled
   terrain occupancy raster (computed engine-side from `Land[]`; cheap, avoids
   shipping the 4096×2048 land array every turn).
4. **New engine addition**: expose the Rust solver through the same channel —
   "enumerate reachable waypoints for current hog" and "test weapon W at
   target T from waypoint P → (score, angle, power, timer) or impossible".
5. `step(macro_action)` → driver translates to engine commands (via the
   solver's action compiler that already exists), engine simulates the turn +
   enemy turns until our next turn, returns next observation + reward.

Vectorize by running N engine processes; they're single-threaded and light.
**First deliverable is a throughput number** (turns/sec/core); everything
downstream is sized by it.

### Action space (macro, all masked to legality)

- **waypoint**: pointer over the enumerated reachable set (incl. "stay")
- **weapon**: one of available ammo (mask by count + solver coverage)
- **target**: pointer over entity tokens (enemy/own hogs, mines, barrels) or a
  coarse terrain cell for area weapons
- **special**: skip turn; later: teleport cell, girder placement, utility use

The solver grounds (waypoint, weapon, target) into concrete commands. If the
solver reports "no viable shot," that combo is masked before sampling — the
policy literally cannot choose an impossible action.

### Observation

- terrain raster, ~256×128 × {solid, indestructible, object-land}, plus water
  line and wind as scalars
- entity tokens: type, team, health, x/y (normalized), damage-this-round
- own-team vector: per-hog health/position, ammo counts, scheme parameters
  (turn time, sudden death timer, mines timer, crate probability…) so one
  model generalizes across schemes
- solver hints appended to each candidate (waypoint, weapon, target) tuple:
  the solver's damage score — the policy learns *when to trust it and what it
  doesn't see* (retaliation, positioning value), not to re-derive it

### Model

Small conv trunk for the raster + transformer over entity tokens; heads:
weapon (categorical), target (pointer/attention over tokens+cells), waypoint
(pointer), special, and value. A few million parameters to start — inference
cost is irrelevant next to simulation cost. Export to ONNX later and embed in
the Rust AI for fast self-play and eventual in-game shipping.

### Training

1. **Stage 0 — scripted floor.** Solver-greedy policy (argmax solver score) ≈
   the built-in AI reimplemented. Sanity baseline and league anchor. Verify
   the whole env loop by playing it vs built-in levels 1–5.
2. **Stage 1 — RL, small action space.** PPO, weapon+target only (no
   movement), 1v1, small maps, Default scheme, opponent = built-in AI + the
   Stage-0 bot. Reward: terminal win ±1, shaped per-turn damage differential
   normalized by starting health. Establish learning-over-baseline.
3. **Stage 2 — full macro space + self-play league.** Add waypoints and skip;
   randomize maps/schemes/team sizes per episode. League: current policy vs
   uniformly sampled past snapshots + scripted anchors (prevents strategy
   collapse; a single frozen opponent gets exploited).
4. **Stage 3 — expand coverage.** Port more weapons into the Rust solver
   (grenade → cluster/melon/mortar family → shotgun/deagle/sniper line-of-fire
   family → dynamite/mine placement → airstrikes), add utility actions
   (teleport, girder, parachute), each unlock widening the mask. Rope as a
   separately-trained frame-level controller only after everything else works.
   (Optional: behavior-clone from community `.hwd` demos if strategy learning
   plateaus — demos are exact input streams on known seeds.)

### Evaluation

- Fixed panel of (seed, map, scheme) triples, held out from training.
- Win rate + Elo vs built-in AI levels 1–5 and vs each league snapshot.
- Report Default / Pro Mode / Shoppa separately; watch for scheme overfit.
- Determinism regression: same seed + same actions → identical checksums
  (the engine's own desync detection is reusable here).

## Milestones (each independently verifiable)

1. **IPC driver PoC** — Python starts a headless engine game (built-in AI vs
   built-in AI), receives the stats, exits cleanly. No new engine code.
2. **State dump** — new IPC message; Python prints hog positions each turn of
   an AI-vs-AI game. Small Pascal addition to `uIO.pas`/`uWorld`.
3. **External turn control** — Python plays a full game with hardcoded
   commands (walk right, bazooka at fixed angle). Proves the input path.
4. **Solver RPC** — reachable-waypoint enumeration (finish the commented-out
   `walk()` in `ai_state/mod.rs`) + per-weapon attack test callable from the
   driver. Verify: drive a one-shot kill end-to-end through solver output.
5. **Gym wrapper + throughput benchmark** — vectorized env, turns/sec/core
   measured. Decision point: policy-heavy vs search-heavy budget split.
6. **Stage-0/Stage-1 training run** — beats built-in level 5 in the
   restricted setting.
7. **League self-play at full action space.**

## Risks

- **Turn stepping granularity**: the engine wasn't built to pause/resume for
  an external slow thinker; the built-in AI thinks in a background thread on a
  time budget. Mitigation: in bot-driven mode, gate `GameTicks` advancement on
  input availability (the netgame path already blocks on missing input — reuse
  that machinery).
- **Solver coverage** is the throughput bottleneck for *capability*: every
  weapon without an attack test is invisible to the policy. Port order above
  is by damage-utility per implementation effort.
- **Rust AI is a moving target upstream** — coordinate or vendor: our fork
  already diverges, and the training harness only needs the FFI surface to
  stay stable.
- **Reward hacking via shaped damage**: cap per-turn shaping, keep terminal
  win dominant, audit replays of high-reward episodes (demos are free — every
  game can be recorded and watched in the GUI).
