"""v1 environment: solver-grounded macro actions.

The policy no longer aims. Actions:
    0  fire bazooka at enemy (solver aim)
    1  fire grenade at enemy (solver aim + timer)
    2  walk toward enemy ~1s, then fire best-scoring weapon
    3  walk away from enemy ~1s, then fire best-scoring weapon
    4  walk toward enemy ~2s, then fire best-scoring weapon
    5  skip turn

Observation (13): v0's 11 features + normalized solver scores for
bazooka and grenade at the current position — the policy sees shot
quality before committing.

Opponent: built-in AI, level sampled per episode from `levels`.
"""

import time

import numpy as np

from hwdriver import EngineGame, Team

AM_BAZOOKA = 3
AM_GRENADE = 1

N_ACTIONS = 6
OBS_DIM = 13
WORLD_SCALE = 2048.0


def norm_score(s):
    if s is None:
        return -1.0
    return float(np.tanh(np.sign(s) * np.log1p(abs(s)) / 12.0))


class HWSolverEnv:
    def __init__(self, levels=(1, 2, 3, 4, 5), seed=None, turntime_ms=15000,
                 max_turns=15, verbose=False):
        self.levels = tuple(levels)
        self.base_seed = seed
        self.turntime_ms = turntime_ms
        self.max_turns = max_turns
        self.verbose = verbose
        self.game = None
        self.episode = 0
        self.turns = 0
        self.opponent_level = None
        self._rng = np.random.RandomState(abs(hash(seed)) % (2**31) if seed else None)
        self._prev_my_health = 0
        self._prev_enemy_health = 0
        self._last_sols = (None, None)
        self._last_dump = None  # last full dumpstate (game.state gets
                                # overwritten by botaim replies)

    # -- engine plumbing ---------------------------------------------------

    def _spawn(self):
        self.opponent_level = int(self._rng.choice(self.levels))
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
                break
            for m in g._recv_messages(timeout=0.5):
                g.handle_message(m)
        return g.state

    def _query(self, command, timeout=10.0):
        g = self.game
        g.state = None
        self._cmd(command)
        deadline = time.monotonic() + timeout
        while g.state is None and not g.game_over:
            if time.monotonic() > deadline:
                raise TimeoutError(f"no reply to {command}")
            for m in g._recv_messages(timeout=0.5):
                g.handle_message(m)
        return g.state

    def _exec_ms(self, ms, max_wall=30.0):
        self._cmd(f"botstep {ms}")
        deadline = time.monotonic() + max_wall
        while True:
            st = self._fresh_state()
            if self.game.game_over or st is None:
                return None
            if (st.get("botstepbudget", 0) <= 0
                    or st.get("currentteam") != "Learner"):
                return st
            if time.monotonic() > deadline:
                raise TimeoutError("budget not consumed")
            time.sleep(0.0005)

    def _awaiting(self, st):
        return (st is not None and st.get("currentteam") == "Learner"
                and st.get("currenthogbotlevel") == 0
                and st.get("botstepbudget", 0) <= 0)

    def _my_turn(self, st):
        return (self._awaiting(st) and st.get("hogdriven")
                and st.get("readytimeleft", 0) == 0)

    def _advance_to_my_turn(self, max_wall=120.0):
        deadline = time.monotonic() + max_wall
        while True:
            if time.monotonic() > deadline:
                raise TimeoutError("advance stalled")
            st = self._fresh_state()
            if self.game.game_over:
                return None
            if self._my_turn(st):
                return st
            if st.get("currentteam") == "Learner":
                if self._awaiting(st):
                    self._exec_ms(1000)
                else:
                    time.sleep(0.0005)
            else:
                time.sleep(0.002)

    def _advance_to_turn_end(self, max_wall=120.0):
        deadline = time.monotonic() + max_wall
        while True:
            if time.monotonic() > deadline:
                raise TimeoutError("turn end stalled")
            st = self._fresh_state()
            if self.game.game_over or st is None:
                return
            if st.get("currentteam") != "Learner":
                return
            if self._awaiting(st):
                self._exec_ms(1000)
            else:
                time.sleep(0.0005)

    # -- hogs/observation --------------------------------------------------

    def _find_hogs(self, st):
        me = enemy = None
        for t in st["teams"]:
            for h in t["hogs"]:
                if t["name"] == "Learner":
                    me = h
                else:
                    enemy = h
        return me, enemy

    def _solve(self, st):
        """Query both weapon solvers for the enemy's position."""
        me, enemy = self._find_hogs(st)
        if enemy is None or "x" not in enemy:
            return None, None
        baz = self._query(f"botaim {enemy['x']} {enemy['y']} b")
        gre = self._query(f"botaim {enemy['x']} {enemy['y']} g")
        if baz is not None and "score" not in baz:
            baz = None
        if gre is not None and "score" not in gre:
            gre = None
        return baz, gre

    def _obs(self, st):
        me, enemy = self._find_hogs(st)
        mx, my_ = me.get("x", 0), me.get("y", 0)
        ex, ey = enemy.get("x", mx), enemy.get("y", my_)
        baz, gre = self._last_sols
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
                norm_score(baz.get("score") if baz else None),
                norm_score(gre.get("score") if gre else None),
            ],
            dtype=np.float32,
        )

    def _healths(self, st):
        me, enemy = self._find_hogs(st)
        return me.get("health", 0), enemy.get("health", 0)

    # -- firing primitives -------------------------------------------------

    def _set_angle(self, target_angle, max_iters=4):
        for _ in range(max_iters):
            st = self._fresh_state()
            if st is None or not self._awaiting(st):
                return
            delta = target_angle - st.get("currenthogangle", 0)
            if abs(delta) <= 2:
                return
            key, rel = ("+down", "-down") if delta > 0 else ("+up", "-up")
            self._cmd(key)
            self._exec_ms(abs(delta))
            self._cmd(rel)

    def _fire_solution(self, sol, weapon):
        st = self._fresh_state()
        if st is None or not self._awaiting(st):
            return
        want = -1 if sol["angle"] < 0 else 1
        if st.get("currenthogdir", 1) != want:
            key, rel = ("+left", "-left") if want < 0 else ("+right", "-right")
            self._cmd(key)
            self._exec_ms(30)
            self._cmd(rel)
        self.game.send(b"esetweap " + bytes([weapon]))
        if weapon == AM_GRENADE and sol.get("time", 0) >= 1000:
            self._cmd(f"timer {min(5, max(1, sol['time'] // 1000))}")
        self._set_angle(abs(sol["angle"]))
        power_ms = max(1, min(1500, sol["power"]))
        self._cmd("+attack")
        self._exec_ms(power_ms)
        self._cmd("-attack")
        self._exec_ms(100)

    def _walk(self, direction, ms):
        key, rel = ("+right", "-right") if direction > 0 else ("+left", "-left")
        self._cmd(key)
        self._exec_ms(ms)
        self._cmd(rel)

    # -- gym API -----------------------------------------------------------

    def reset(self):
        self.close()
        self.episode += 1
        self.turns = 0
        self._spawn()
        st = self._advance_to_my_turn()
        if st is None:
            self.close()
            self._spawn()
            st = self._advance_to_my_turn()
            if st is None:
                raise RuntimeError("game ended before first turn twice")
        self._prev_my_health, self._prev_enemy_health = self._healths(st)
        self._last_dump = st
        self._last_sols = self._solve(st)
        return self._obs(st)

    def step(self, action):
        assert 0 <= action < N_ACTIONS
        st = self._last_dump
        baz, gre = self._last_sols

        if action == 5:
            self._cmd("skip")
            self._exec_ms(100)
        else:
            if action in (2, 3, 4):
                me, enemy = self._find_hogs(st)
                toward = 1 if enemy.get("x", 0) >= me.get("x", 0) else -1
                direction = toward if action in (2, 4) else -toward
                self._walk(direction, 2000 if action == 4 else 1000)
                st2 = self._fresh_state()
                if st2 is not None and self._awaiting(st2):
                    baz, gre = self._solve(st2)
            if action == 0:
                sol, weapon = baz, AM_BAZOOKA
            elif action == 1:
                sol, weapon = gre, AM_GRENADE
            else:
                b = baz.get("score", -10**9) if baz else -10**9
                g = gre.get("score", -10**9) if gre else -10**9
                sol, weapon = ((baz, AM_BAZOOKA) if b >= g else (gre, AM_GRENADE))
            if sol and sol.get("score", -1) >= 0:
                self._fire_solution(sol, weapon)
            else:
                self._cmd("skip")
                self._exec_ms(100)

        self.turns += 1
        self._advance_to_turn_end()
        st = self._advance_to_my_turn()

        if st is None:
            my_h, en_h = self._final_healths()
            reward = self._turn_reward(my_h, en_h)
            reward += 10.0 if en_h <= 0 and my_h > 0 else -10.0
            return np.zeros(OBS_DIM, dtype=np.float32), reward, True, {
                "win": en_h <= 0 < my_h, "my_health": my_h,
                "enemy_health": en_h, "level": self.opponent_level}

        my_h, en_h = self._healths(st)
        reward = self._turn_reward(my_h, en_h)
        self._prev_my_health, self._prev_enemy_health = my_h, en_h
        self._last_dump = st
        self._last_sols = self._solve(st)
        done = self.turns >= self.max_turns
        if done:
            reward -= 2.0
        return self._obs(st), reward, done, {"level": self.opponent_level}

    def _turn_reward(self, my_h, en_h):
        dealt = self._prev_enemy_health - en_h
        taken = self._prev_my_health - my_h
        return (dealt - 0.5 * taken) / 25.0

    def _final_healths(self):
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

    env = HWSolverEnv(levels=(5,), seed="v1test")
    t0 = time.time()
    obs = env.reset()
    print("obs:", np.round(obs, 3))
    done, total, turns = False, 0.0, 0
    while not done:
        obs, r, done, info = env.step(0)  # always bazooka solver shot
        total += r
        turns += 1
        print(f"  turn {turns}: r={r:+.2f}")
    print(f"episode: {turns} turns, return {total:+.2f}, info={info}, "
          f"wall={time.time() - t0:.1f}s")
    env.close()
