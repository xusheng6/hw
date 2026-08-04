"""Milestone 3: externally control one team via IPC.

Team Learner (BotLevel 0) is frozen by the engine whenever it must act;
we grant simulation time with `botstep` after queueing commands. Team
Bravo is the built-in AI at level 1.
"""

import time

from hwdriver import EngineGame, Team

AM_BAZOOKA = 3


class ControlledGame(EngineGame):
    def __init__(self, **kw):
        teams = [
            Team("Learner", 1086988, 0),   # BotLevel 0 = externally driven
            Team("Bravo", 14100255, 1),
        ]
        super().__init__(teams=teams, **kw)
        self.my_team = "Learner"
        self.turns_played = 0
        self._acted_this_turn = False

    # -- engine interaction ------------------------------------------------

    def cmd(self, *cmds):
        """Queue engine console commands (executed immediately on receipt)."""
        self.send(*("e" + c for c in cmds))

    def step_ms(self, ms):
        self.cmd(f"botstep {ms}")

    def fresh_state(self, timeout=10.0):
        """Request a state dump and wait for it."""
        self.state = None
        self.request_state()
        deadline = time.monotonic() + timeout
        while self.state is None:
            if time.monotonic() > deadline:
                raise TimeoutError("no state dump received")
            for m in self._recv_messages(timeout=0.5):
                self.handle_message(m)
            if self.game_over:
                return None
        return self.state

    def awaiting_input(self, st):
        """Engine is frozen waiting for us to grant sim time."""
        return (
            st is not None
            and st.get("currentteam") == self.my_team
            and st.get("currenthogbotlevel") == 0
            and st.get("botstepbudget", 0) <= 0
        )

    def my_turn(self, st):
        return (
            self.awaiting_input(st)
            and st.get("hogdriven")
            and st.get("readytimeleft", 0) == 0
        )

    # -- policy: walk a bit, then fire bazooka at current angle ------------

    def play_turn(self, st):
        me = st["currenthog"]
        print(f"[turn {self.turns_played}] {me} acts at "
              f"t={st['ticks']}ms wind={st['wind']:+.2f}")
        # walk right for 600 sim-ms
        self.cmd("+right")
        self.step_ms(600)
        self.cmd("-right")
        # select bazooka
        self.send(b"esetweap " + bytes([AM_BAZOOKA]))
        # aim up a little for 400 sim-ms
        self.cmd("+up")
        self.step_ms(400)
        self.cmd("-up")
        # charge for 500 sim-ms and release
        self.cmd("+attack")
        self.step_ms(500)
        self.cmd("-attack")
        self.turns_played += 1

    def run_controlled(self, max_seconds=600, max_turns=8):
        self.start()
        deadline = time.monotonic() + max_seconds
        while not self.game_over and time.monotonic() < deadline:
            if self.proc.poll() is not None:
                # engine exited: drain remaining messages ('q', stats)
                try:
                    for m in self._recv_messages(timeout=0.5):
                        self.handle_message(m)
                except (ConnectionError, OSError):
                    pass
                if not self.game_over:
                    raise RuntimeError(f"engine died: {self.proc.returncode}")
                break
            st = self.fresh_state()
            if self.game_over:
                break
            if st.get("currentteam") != self.my_team:
                self._acted_this_turn = False
                time.sleep(0.02)  # enemy turn simulates freely
            elif not self.awaiting_input(st):
                time.sleep(0.005)  # budget still draining
            elif self.my_turn(st) and not self._acted_this_turn:
                if self.turns_played >= max_turns:
                    print("turn limit reached, skipping")
                    self.cmd("skip")
                else:
                    self.play_turn(st)
                self._acted_this_turn = True
                self.step_ms(200)
            else:
                # ready phase, shot flight, or retreat: keep sim moving
                self.step_ms(500)
        self.close()
        return self.stats


if __name__ == "__main__":
    t0 = time.time()
    game = ControlledGame(
        seed="m3-test-1",
        extra_config=["e$template_filter 1", "etheme Nature",
                      "e$ready 1", "e$turntime 30000"],
    )
    stats = game.run_controlled()
    print(f"done in {time.time() - t0:.1f}s, {game.turns_played} turns played")
    for kind, text in stats:
        print(f"  stat {kind}: {text}")
