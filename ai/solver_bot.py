"""Stage-0 scripted bot: fire the classical solver's bazooka solution
every turn. No learning — this is the search-based floor (and sanity
check for the solver-grounded action primitive the RL policy will use).
"""

import time

from hwdriver import EngineGame, Team

AM_BAZOOKA = 3


class SolverGame(EngineGame):
    def __init__(self, opponent_level=5, **kw):
        teams = [
            Team("Solver", 1086988, 0, hogs=("Solo",)),
            Team("Enemy", 14100255, opponent_level, hogs=("Rival",)),
        ]
        kw.setdefault("extra_config", [
            "e$template_filter 1", "etheme Nature",
            "e$ready 1", "e$turntime 15000",
        ])
        super().__init__(teams=teams, **kw)
        self.turns_played = 0
        self._acted = False

    # -- plumbing (same discipline as hwenv) -------------------------------

    def cmd(self, *cmds):
        self.send(*("e" + c if isinstance(c, str) else b"e" + c for c in cmds))

    def fresh_state(self, timeout=20.0):
        self.state = None
        self.request_state()
        deadline = time.monotonic() + timeout
        while self.state is None and not self.game_over:
            if time.monotonic() > deadline:
                raise TimeoutError("no state dump")
            if self.proc.poll() is not None:
                try:
                    for m in self._recv_messages(timeout=0.5):
                        self.handle_message(m)
                except (ConnectionError, OSError):
                    pass
                break
            for m in self._recv_messages(timeout=0.5):
                self.handle_message(m)
        return self.state

    def query(self, command, timeout=10.0):
        """Send a command that replies with one x/X JSON blob; return it."""
        self.state = None
        self.cmd(command)
        deadline = time.monotonic() + timeout
        while self.state is None and not self.game_over:
            if time.monotonic() > deadline:
                raise TimeoutError(f"no reply to {command}")
            for m in self._recv_messages(timeout=0.5):
                self.handle_message(m)
        return self.state

    def exec_ms(self, ms, max_wall=30.0):
        self.cmd(f"botstep {ms}")
        deadline = time.monotonic() + max_wall
        while True:
            st = self.fresh_state()
            if self.game_over or st is None:
                return None
            if st.get("botstepbudget", 0) <= 0 or st.get("currentteam") != "Solver":
                return st
            if time.monotonic() > deadline:
                raise TimeoutError("budget not consumed")
            time.sleep(0.001)

    def awaiting(self, st):
        return (st is not None and st.get("currentteam") == "Solver"
                and st.get("currenthogbotlevel") == 0
                and st.get("botstepbudget", 0) <= 0)

    def my_turn(self, st):
        return (self.awaiting(st) and st.get("hogdriven")
                and st.get("readytimeleft", 0) == 0)

    # -- solver-grounded shot ---------------------------------------------

    def set_angle(self, target_angle, max_iters=4):
        """Drive hog Angle to target via timed up/down presses (closed loop)."""
        for _ in range(max_iters):
            st = self.fresh_state()
            if st is None or not self.awaiting(st):
                return
            cur = st.get("currenthogangle", 0)
            delta = target_angle - cur
            if abs(delta) <= 2:
                return
            key, rel = ("+down", "-down") if delta > 0 else ("+up", "-up")
            self.cmd(key)
            self.exec_ms(abs(delta))
            self.cmd(rel)

    def play_turn(self, st):
        me = None
        enemy = None
        for t in st["teams"]:
            for h in t["hogs"]:
                if "x" not in h:
                    continue
                if t["name"] == "Solver":
                    me = h
                else:
                    enemy = h
        if enemy is None or me is None:
            self.cmd("skip")
            self.exec_ms(100)
            return

        sol = self.query(f"botaim {enemy['x']} {enemy['y']}")
        if not sol or sol.get("score", -1) < 0 or "angle" not in sol:
            self.cmd("skip")
            self.exec_ms(100)
            return

        # face the right way (solver angle sign: negative = left)
        want = -1 if sol["angle"] < 0 else 1
        st2 = self.fresh_state()
        if st2 and st2.get("currenthogdir", 1) != want:
            key, rel = ("+left", "-left") if want < 0 else ("+right", "-right")
            self.cmd(key)
            self.exec_ms(30)
            self.cmd(rel)

        self.send(b"esetweap " + bytes([AM_BAZOOKA]))
        self.set_angle(abs(sol["angle"]))
        power_ms = max(1, min(1500, sol["power"]))
        self.cmd("+attack")
        self.exec_ms(power_ms)
        self.cmd("-attack")
        self.exec_ms(100)
        self.turns_played += 1

    def run_bot(self, max_seconds=240, max_turns=30):
        self.start()
        deadline = time.monotonic() + max_seconds
        while not self.game_over and time.monotonic() < deadline:
            if self.proc.poll() is not None:
                try:
                    for m in self._recv_messages(timeout=0.5):
                        self.handle_message(m)
                except (ConnectionError, OSError):
                    pass
                break
            st = self.fresh_state()
            if self.game_over:
                break
            if st.get("currentteam") != "Solver":
                self._acted = False
                time.sleep(0.02)
            elif not self.awaiting(st):
                time.sleep(0.005)
            elif self.my_turn(st) and not self._acted:
                if self.turns_played >= max_turns:
                    self.cmd("skip")
                else:
                    self.play_turn(st)
                self._acted = True
                self.cmd("botstep 200")
            else:
                self.cmd("botstep 500")
        self.close()
        return self.stats


def team_healths(stats):
    hs = {}
    for kind, text in stats:
        if kind == "T":
            parts = text.split(":")
            hs[parts[0]] = int(parts[1])
    return hs


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=10)
    ap.add_argument("--opponent", type=int, default=5)
    ap.add_argument("--demo-dir", default=None)
    args = ap.parse_args()
    if args.demo_dir:
        import os
        os.makedirs(args.demo_dir, exist_ok=True)

    wins = 0
    for i in range(args.games):
        t0 = time.time()
        g = SolverGame(opponent_level=args.opponent, seed=f"solverbot-{i}")
        stats = g.run_bot()
        hs = team_healths(stats)
        won = hs.get("Solver", 0) > 0 and hs.get("Enemy", 1) == 0
        wins += won
        if args.demo_dir:
            g.save_demo(f"{args.demo_dir}/game{i:02d}_{'win' if won else 'loss'}.hwd")
        print(f"game {i}: {'WIN ' if won else 'loss'} healths={hs} "
              f"turns={g.turns_played} wall={time.time() - t0:.1f}s")
    print(f"\nsolver bot vs level-{args.opponent}: {wins}/{args.games} wins")
