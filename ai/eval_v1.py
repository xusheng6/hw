"""Evaluate a v1 checkpoint per opponent level with clean samples.

Usage:
    .venv/bin/python eval_v1.py --ckpt runs/v1/policy_final.pt \
        --per-level 40 --demo-dir runs/v1-demos
    .venv/bin/python eval_v1.py --random --per-level 40   # baseline
"""

import argparse
import os
import time

import numpy as np
import torch

from hwenv_solver import HWSolverEnv, N_ACTIONS
from train_v1 import PolicyNet


def run_level(policy, level, episodes, seed, demo_dir=None, sample=False):
    env = HWSolverEnv(levels=(level,), seed=f"{seed}-l{level}")
    wins, dmgs, my_hs, lens = [], [], [], []
    for ep in range(episodes):
        obs = env.reset()
        done, turns, info = False, 0, {}
        while not done:
            if policy is None:
                a = np.random.randint(N_ACTIONS)
            else:
                with torch.no_grad():
                    logits, _ = policy(torch.as_tensor(obs).unsqueeze(0))
                    if sample:
                        a = int(torch.distributions.Categorical(
                            logits=logits).sample())
                    else:
                        a = int(logits.argmax())
            obs, r, done, info = env.step(a)
            turns += 1
        wins.append(bool(info.get("win", False)))
        dmgs.append(100 - (info.get("enemy_health") or 0))
        my_hs.append(info.get("my_health") or 0)
        lens.append(turns)
        if demo_dir and env.game is not None:
            tag = "win" if wins[-1] else "loss"
            env.game.save_demo(f"{demo_dir}/l{level}_ep{ep:02d}_{tag}.hwd")
    env.close()
    return {
        "level": level,
        "win": float(np.mean(wins)),
        "dmg": float(np.mean(dmgs)),
        "my_health": float(np.mean(my_hs)),
        "len": float(np.mean(lens)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/v1/policy_final.pt")
    ap.add_argument("--per-level", type=int, default=40)
    ap.add_argument("--levels", default="1,2,3,4,5")
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--sample", action="store_true",
                    help="sample actions instead of argmax")
    ap.add_argument("--seed", default="v1eval")
    ap.add_argument("--demo-dir", default=None)
    args = ap.parse_args()
    if args.demo_dir:
        os.makedirs(args.demo_dir, exist_ok=True)

    policy = None
    if not args.random:
        policy = PolicyNet()
        policy.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
        policy.eval()

    label = "random" if args.random else args.ckpt
    t0 = time.time()
    rows = []
    for level in (int(x) for x in args.levels.split(",")):
        r = run_level(policy, level, args.per_level, args.seed,
                      args.demo_dir, args.sample)
        rows.append(r)
        print(f"level {level}: win={r['win']:.2f} dmg={r['dmg']:.1f} "
              f"my_hp={r['my_health']:.1f} len={r['len']:.1f}", flush=True)

    overall = float(np.mean([r["win"] for r in rows]))
    print(f"\n== {label}, {args.per_level} eps/level "
          f"({time.time() - t0:.0f}s) ==")
    print(f"overall win rate: {overall:.2f}")
    for r in rows:
        print(f"  vs level {r['level']}: {r['win']:.2f}")


if __name__ == "__main__":
    main()
