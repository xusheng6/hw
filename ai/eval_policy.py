"""Evaluate a trained checkpoint: greedy action selection over N episodes.

Usage:
    .venv/bin/python eval_policy.py --ckpt runs/v0/policy.pt --episodes 20
    .venv/bin/python eval_policy.py --random --episodes 20   # baseline
"""

import argparse
import time

import numpy as np
import torch

from hwenv import HWEnv, N_ACTIONS
from train_ppo import PolicyNet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/v0/policy.pt")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--opponent", type=int, default=5)
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--seed", default="eval")
    ap.add_argument("--demo-dir", default=None,
                    help="save each episode as a .hwd demo (watch in GUI with"
                         " build/bin/hwengine <file> --prefix <data>)")
    args = ap.parse_args()
    if args.demo_dir:
        import os
        os.makedirs(args.demo_dir, exist_ok=True)

    policy = None
    if not args.random:
        policy = PolicyNet()
        policy.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
        policy.eval()

    env = HWEnv(opponent_level=args.opponent, seed=args.seed)
    wins, dmgs, suicides, lengths, returns = [], [], [], [], []
    t0 = time.time()
    for ep in range(args.episodes):
        obs = env.reset()
        done, total, turns, info = False, 0.0, 0, {}
        while not done:
            if policy is None:
                action = np.random.randint(N_ACTIONS)
            else:
                with torch.no_grad():
                    logits, _ = policy(torch.as_tensor(obs).unsqueeze(0))
                    action = int(logits.argmax())
            obs, r, done, info = env.step(action)
            total += r
            turns += 1
        enemy_h = info.get("enemy_health")
        my_h = info.get("my_health")
        wins.append(bool(info.get("win", False)))
        if enemy_h is not None:
            dmgs.append(100 - enemy_h)
            suicides.append(my_h == 0 and enemy_h >= 95)
        else:
            dmgs.append(0)
            suicides.append(False)
        lengths.append(turns)
        returns.append(total)
        if args.demo_dir and env.game is not None:
            tag = "win" if wins[-1] else "loss"
            env.game.save_demo(f"{args.demo_dir}/ep{ep:02d}_{tag}.hwd")
        print(f"ep{ep:02d}: turns={turns:2d} return={total:+6.1f} "
              f"win={wins[-1]} enemy_hp_left={enemy_h}")
    env.close()

    label = "random" if args.random else args.ckpt
    print(f"\n== {label} vs level-{args.opponent} AI, {args.episodes} episodes "
          f"({time.time() - t0:.0f}s) ==")
    print(f"win rate:       {np.mean(wins):.2f}")
    print(f"mean return:    {np.mean(returns):+.2f}")
    print(f"mean enemy dmg: {np.mean(dmgs):.1f}")
    print(f"suicide rate:   {np.mean(suicides):.2f}")
    print(f"mean ep length: {np.mean(lengths):.1f} turns")


if __name__ == "__main__":
    main()
