"""Gym-style turn-level environment over the headless Hedgewars engine.

v0 scope (quick-experiment tier):
  - 1 hog (Learner, externally driven) vs 1 hog (built-in AI).
  - Action: discrete (aim_bucket, charge_bucket); weapon fixed to bazooka;
    hog auto-faces the enemy before aiming.
  - Observation: small float vector (own/enemy position+health, relative
    offset, wind, current aim angle, facing).
  - Reward: damage dealt - 0.5 * damage taken per turn, +/-10 terminal.

The engine freezes whenever the Learner must act (botStepBudget gate), so
stepping is deterministic sim-time, decoupled from wall clock.
"""

import time

import numpy as np

from hwdriver import EngineGame, Team

AM_BAZOOKA = 3

AIM_BUCKETS = (-800, -400, -200, -100, 0, 100, 200, 400, 800)  # ms of +up/-up
CHARGE_BUCKETS = (150, 300, 450, 700, 1000)  # ms of holding attack
N_ACTIONS = len(AIM_BUCKETS) * len(CHARGE_BUCKETS)
OBS_DIM = 11

WORLD_SCALE = 2048.0


class HWEnv:
    def __init__(self, opponent_level=5, seed=None, turntime_ms=15000,
                 max_turns=15, verbose=False):
        self.opponent_level = opponent_level
        self.base_seed = seed
        self.turntime_ms = turntime_ms
        self.max_turns = max_turns
        self.verbose = verbose
        self.game = None
        self.episode = 0
        self.turns = 0
        self._prev_my_health = 0
        self._prev_enemy_health = 0

    # -- engine plumbing ---------------------------------------------------

    def _spawn(self):
        seed = (f"{self.base_seed}-{self.episode}"
                if self.base_seed is not None else None)
        self.game = EngineGame(
            seed=seed,
            teams=[
                Team("Learner", 1086988, 0, hogs=("Solo",)),
                Team("Enemy", 14100255, self.opponent_level, hogs=("Rival",)),
            ],
            extra_config=[
                "e$template_filter 1",
                "etheme Nature",
                "e$ready 1",
                f"e$turntime {self.turntime_ms}",
            ],
            verbose=self.verbose,
        )
        self.game.start()

    def _cmd(self, *cmds):
        self.game.send(*("e" + c if isinstance(c, str) else b"e" + c
                         for c in cmds))

    def _step_ms(self, ms):
        self._cmd(f"botstep {ms}")

    def _exec_ms(self, ms, max_wall=30.0):
        """Grant sim time and wait until the engine has consumed it, so the
        next queued command executes strictly after this much sim time."""
        self._step_ms(ms)
        deadline = time.monotonic() + max_wall
        while True:
            st = self._fresh_state()
            if self.game.game_over or st is None:
                return
            if st.get("botstepbudget", 0) <= 0:
                return
            if st.get("currentteam") != "Learner":
                return  # turn ended mid-grant; leftover budget is moot
            if time.monotonic() > deadline:
                raise TimeoutError("botstep budget not consumed")
            time.sleep(0.001)

    def _fresh_state(self, timeout=20.0):
        g = self.game
        g.state = None
        g.request_state()
        deadline = time.monotonic() + timeout
        while g.state is None and not g.game_over:
            if time.monotonic() > deadline:
                raise TimeoutError("no state dump")
            if g.proc.poll() is not None:
                try:
                    for m in g._recv_messages(timeout=0.5):
                        g.handle_message(m)
                except (ConnectionError, OSError):
                    pass
                if not g.game_over:
                    raise RuntimeError("engine died")
                break
            for m in g._recv_messages(timeout=0.5):
                g.handle_message(m)
        return g.state

    def _awaiting_input(self, st):
        return (
            st is not None
            and st.get("currentteam") == "Learner"
            and st.get("currenthogbotlevel") == 0
            and st.get("botstepbudget", 0) <= 0
        )

    def _my_turn(self, st):
        return (self._awaiting_input(st) and st.get("hogdriven")
                and st.get("readytimeleft", 0) == 0)

    def _advance_to_my_turn(self, max_wall=120.0):
        """Run the sim until the Learner must act or the game ends."""
        deadline = time.monotonic() + max_wall
        while True:
            if time.monotonic() > deadline:
                raise TimeoutError("advance_to_my_turn stalled")
            st = self._fresh_state()
            if self.game.game_over:
                return None
            if self._my_turn(st):
                return st
            if st.get("currentteam") == "Learner":
                if self._awaiting_input(st):
                    self._step_ms(500)  # ready phase / retreat / shot flight
                else:
                    time.sleep(0.002)  # budget draining
            else:
                time.sleep(0.01)  # enemy simulates freely

    def _advance_to_turn_end(self, max_wall=120.0):
        """After acting, burn sim time until our turn is over (shot flight,
        retreat) so the next my-turn detection is a genuinely new turn."""
        deadline = time.monotonic() + max_wall
        while True:
            if time.monotonic() > deadline:
                raise TimeoutError("advance_to_turn_end stalled")
            st = self._fresh_state()
            if self.game.game_over or st is None:
                return
            if st.get("currentteam") != "Learner":
                return
            if self._awaiting_input(st):
                self._step_ms(500)
            else:
                time.sleep(0.002)

    # -- observation/reward ------------------------------------------------

    def _find_hogs(self, st):
        me = enemy = None
        for t in st["teams"]:
            for h in t["hogs"]:
                if t["name"] == "Learner":
                    me = h
                else:
                    enemy = h
        return me, enemy

    def _obs(self, st):
        me, enemy = self._find_hogs(st)
        mx, my_ = me.get("x", 0), me.get("y", 0)
        ex, ey = enemy.get("x", mx), enemy.get("y", my_)
        return np.array(
            [
                mx / WORLD_SCALE,
                my_ / WORLD_SCALE,
                me.get("health", 0) / 100.0,
                ex / WORLD_SCALE,
                ey / WORLD_SCALE,
                enemy.get("health", 0) / 100.0,
                (ex - mx) / WORLD_SCALE,
                (ey - my_) / WORLD_SCALE,
                st.get("wind", 0.0),
                st.get("currenthogangle", 0) / 2048.0,
                float(st.get("currenthogdir", 1)),
            ],
            dtype=np.float32,
        )

    def _healths(self, st):
        me, enemy = self._find_hogs(st)
        return me.get("health", 0), enemy.get("health", 0)

    # -- gym API -----------------------------------------------------------

    def reset(self):
        self.close()
        self.episode += 1
        self.turns = 0
        self._spawn()
        st = self._advance_to_my_turn()
        if st is None:  # pathological instant end; try once more
            self.close()
            self._spawn()
            st = self._advance_to_my_turn()
            if st is None:
                raise RuntimeError("game ended before first turn twice")
        self._prev_my_health, self._prev_enemy_health = self._healths(st)
        return self._obs(st)

    def step(self, action):
        assert 0 <= action < N_ACTIONS
        aim_ms = AIM_BUCKETS[action // len(CHARGE_BUCKETS)]
        charge_ms = CHARGE_BUCKETS[action % len(CHARGE_BUCKETS)]

        st = self.game.state
        me, enemy = self._find_hogs(st)
        # face the enemy
        facing = st.get("currenthogdir", 1)
        want = 1 if enemy.get("x", 0) >= me.get("x", 0) else -1
        if facing != want:
            key = "+right" if want > 0 else "+left"
            rel = "-right" if want > 0 else "-left"
            self._cmd(key)
            self._exec_ms(30)
            self._cmd(rel)
        # weapon + aim + fire
        self._cmd(b"setweap " + bytes([AM_BAZOOKA]))
        if aim_ms != 0:
            key, rel = ("+up", "-up") if aim_ms > 0 else ("+down", "-down")
            self._cmd(key)
            self._exec_ms(abs(aim_ms))
            self._cmd(rel)
        self._cmd("+attack")
        self._exec_ms(charge_ms)
        self._cmd("-attack")
        self._exec_ms(200)

        self.turns += 1
        self._advance_to_turn_end()
        st = self._advance_to_my_turn()

        if st is None:  # game over
            my_h, en_h = self._final_healths()
            reward = self._turn_reward(my_h, en_h)
            reward += 10.0 if en_h <= 0 and my_h > 0 else -10.0
            return np.zeros(OBS_DIM, dtype=np.float32), reward, True, {
                "win": en_h <= 0 < my_h, "my_health": my_h, "enemy_health": en_h}

        my_h, en_h = self._healths(st)
        reward = self._turn_reward(my_h, en_h)
        self._prev_my_health, self._prev_enemy_health = my_h, en_h
        done = self.turns >= self.max_turns
        if done:
            reward -= 2.0  # ran out of turns without deciding the game
        return self._obs(st), reward, done, {}

    def _turn_reward(self, my_h, en_h):
        dealt = self._prev_enemy_health - en_h
        taken = self._prev_my_health - my_h
        return (dealt - 0.5 * taken) / 25.0

    def _final_healths(self):
        """Extract final team healths from end-of-game stats ('T' entries)."""
        my_h = en_h = 0
        for kind, text in self.game.stats:
            if kind == "T":
                name, health = text.split(":")[0], text.split(":")[1]
                if name == "Learner":
                    my_h = int(health)
                else:
                    en_h = int(health)
        return my_h, en_h

    def close(self):
        if self.game is not None:
            try:
                self.game.close()
            except Exception:
                pass
            self.game = None


if __name__ == "__main__":
    import random

    env = HWEnv(opponent_level=5, seed="envtest")
    t0 = time.time()
    obs = env.reset()
    print("reset obs:", np.round(obs, 3))
    total = 0.0
    done = False
    turns = 0
    while not done:
        obs, r, done, info = env.step(random.randrange(N_ACTIONS))
        total += r
        turns += 1
        print(f"  turn {turns}: r={r:+.2f} obs_enemy_hp={obs[5]:.2f}")
    print(f"episode: {turns} turns, return {total:+.2f}, "
          f"info={info}, wall={time.time() - t0:.1f}s")
    env.close()
