"""Driver for headless hwengine: speaks the frontend<->engine IPC protocol.

The engine is spawned with --internal --port N and connects back to us over
TCP on localhost. Wire format in both directions: one length byte followed by
that many payload bytes. Payloads the engine sends for synced game commands
carry a 2-byte big-endian GameTicks timestamp at the end; config/control
messages don't.

Milestone 1: configure a game between two built-in AI teams, watch it play
out, collect the end-of-game stats.
"""

import json
import os
import random
import socket
import subprocess
import tempfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE = os.path.join(REPO, "build", "bin", "hwengine")
DATA_PREFIX = os.path.join(REPO, "share", "hedgewars", "Data")

# Default weapon scheme (frontend-qt6/weapons.h AMMOLINE_DEFAULT_*)
AMMO_QT = "939192942219912103223511100120000000021110010101111100010001"
AMMO_PROB = "040504054160065554655446477657666666615551010111541111111073"
AMMO_DELAY = "000000000000020550000004000700400000000022000000060002000000"
AMMO_CRATE = "131111031211111112311411111111111111121111111111111111111111"


def msg(s):
    """Frame one protocol message: length byte + payload."""
    b = s.encode("utf-8") if isinstance(s, str) else s
    assert len(b) <= 255
    return bytes([len(b)]) + b


class Team:
    def __init__(self, name, color, botlevel, hogs=("Hog1", "Hog2"), health=100):
        self.name = name
        self.color = color  # signed decimal string of RGB, as the frontend sends it
        self.botlevel = botlevel  # 0 human, 1 strongest AI .. 5 weakest AI
        self.hogs = hogs
        self.health = health

    def config(self):
        out = []
        out.append(f"eaddteam 00000000000000000000000000000000 {self.color} {self.name}")
        out.append("egrave Statue")
        out.append("efort Plane")
        out.append("evoicepack Default")
        out.append("eflag hedgewars")
        for hog in self.hogs:
            out.append(f"eaddhh {self.botlevel} {self.health} {hog}")
            out.append("ehat NoHat")
        return out


class EngineGame:
    """One engine process + IPC connection."""

    def __init__(self, seed=None, teams=None, extra_config=(), verbose=False,
                 engine=ENGINE, data_prefix=DATA_PREFIX):
        self.seed = seed if seed is not None else str(random.randrange(2**64))
        self.teams = teams or [
            Team("Alpha", 1086988, 1),
            Team("Bravo", 14100255, 1),
        ]
        self.extra_config = list(extra_config)
        self.verbose = verbose
        self.engine = engine
        self.data_prefix = data_prefix
        self.stats = []
        self.game_over = False
        self.interrupted = False
        self.proc = None
        self.conn = None
        self._recv_buf = b""
        self._state_buf = b""
        self.state = None  # last parsed dumpstate JSON
        self._user_dir = tempfile.mkdtemp(prefix="hwuser_")
        # Demo recording: config stream + engine-echoed synced commands,
        # in engine demo-file framing. Written by save_demo().
        self.record = bytearray()
        # message types we consume; everything else is a synced echo that
        # belongs in the demo (mirrors the frontend's default-branch append)
        self._handled_msgs = set("C?!iqQEsbVvW~Hm" + "xX")

    # -- wire helpers ------------------------------------------------------

    def _send_raw(self, data):
        self.conn.sendall(data)

    def send(self, *messages):
        self._send_raw(b"".join(msg(m) for m in messages))

    def _recv_messages(self, timeout=15.0):
        """Yield complete messages as bytes; blocks up to timeout for data."""
        self.conn.settimeout(timeout)
        try:
            data = self.conn.recv(4096)
        except socket.timeout:
            return
        if not data:
            raise ConnectionError("engine closed IPC connection")
        self._recv_buf += data
        while self._recv_buf:
            n = self._recv_buf[0]
            if len(self._recv_buf) < n + 1:
                break
            payload = self._recv_buf[1 : n + 1]
            self._recv_buf = self._recv_buf[n + 1 :]
            yield payload

    # -- game config -------------------------------------------------------

    def config_messages(self):
        cfg = ["TL", f"eseed {self.seed}"]
        cfg += self.extra_config
        for team in self.teams:
            cfg.append(f"eammloadt {AMMO_QT}")
            cfg.append(f"eammprob {AMMO_PROB}")
            cfg.append(f"eammdelay {AMMO_DELAY}")
            cfg.append(f"eammreinf {AMMO_CRATE}")
            cfg.append("eammstore")
            cfg += team.config()
        return cfg

    # -- lifecycle ---------------------------------------------------------

    def start(self):
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        listener.listen(1)

        args = [
            self.engine,
            "--internal",
            "--port", str(port),
            "--prefix", self.data_prefix,
            "--user-prefix", self._user_dir,
            "--nomusic", "--nosound",
            "--stats-only",
        ]
        self.proc = subprocess.Popen(
            args,
            stdout=subprocess.DEVNULL if not self.verbose else None,
            stderr=subprocess.DEVNULL if not self.verbose else None,
        )
        listener.settimeout(15.0)
        self.conn, _ = listener.accept()
        listener.close()

    def handle_message(self, m):
        """Dispatch one engine->frontend message. Override/extend in subclasses."""
        cmd = chr(m[0]) if m else ""
        if cmd and cmd not in self._handled_msgs:
            self.record += msg(m)
        if cmd == "C":
            cfg = self.config_messages()
            self.send(*cfg)
            for c in cfg:
                c = "TD" if c == "TL" else c
                self.record += msg(c)
        elif cmd == "?":
            self.send("!")
        elif cmd == "i":
            # stats: 'i' + kind char + text
            self.stats.append((chr(m[1]), m[2:].decode("utf-8", "replace")))
        elif cmd == "q":
            self.game_over = True
        elif cmd == "Q":
            self.interrupted = True
            self.game_over = True
        elif cmd == "x":
            self._state_buf += m[1:]
        elif cmd == "X":
            self.state = json.loads(self._state_buf.decode("utf-8", "replace"))
            self._state_buf = b""
        elif cmd == "E":
            raise RuntimeError("engine fatal error: " + m[1:].decode("utf-8", "replace"))
        elif self.verbose:
            print(f"[msg] {cmd!r} {m[1:]!r}")
        return cmd

    def request_state(self):
        self.send("edumpstate")

    def save_demo(self, path):
        with open(path, "wb") as f:
            f.write(self.record)

    def run(self, max_seconds=300, on_state=None, state_interval=None):
        """Run until game end; returns stats list.

        If state_interval is set, request a state dump every that many
        seconds and call on_state(state) when one arrives.
        """
        self.start()
        deadline = time.monotonic() + max_seconds
        last_poll = 0.0
        try:
            while not self.game_over:
                if time.monotonic() > deadline:
                    raise TimeoutError("game did not finish in time")
                if self.proc.poll() is not None and not self.game_over:
                    raise RuntimeError(
                        f"engine exited early with code {self.proc.returncode}")
                if state_interval and time.monotonic() - last_poll > state_interval:
                    last_poll = time.monotonic()
                    self.request_state()
                for m in self._recv_messages(timeout=0.2):
                    if self.handle_message(m) == "X" and on_state:
                        on_state(self.state)
        finally:
            self.close()
        return self.stats

    def close(self):
        if self.conn:
            try:
                self.conn.close()
            except OSError:
                pass
        if self.proc and self.proc.poll() is None:
            self.proc.wait(timeout=10)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--seed", default=None)
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    def print_state(st):
        hogs = [
            f"{h['name']}({t['name']}) hp={h.get('health', 0)}"
            + (f" @{h['x']},{h['y']}" if "x" in h else " DEAD")
            for t in st["teams"]
            for h in t["hogs"]
        ]
        print(f"t={st['ticks']}ms turn={st.get('currentteam', '?')} "
              f"wind={st['wind']:+.2f} | " + "; ".join(hogs))

    t0 = time.time()
    game = EngineGame(seed=args.seed, verbose=args.verbose,
                      extra_config=["e$template_filter 1", "etheme Nature"])
    stats = game.run(on_state=print_state, state_interval=0.5)
    dt = time.time() - t0
    print(f"game finished in {dt:.2f}s, seed={game.seed}")
    for kind, text in stats:
        print(f"  stat {kind}: {text}")
