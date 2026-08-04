"""Overnight PPO run on the v1 solver-grounded environment.

The policy chooses among 6 macro actions (weapon choice, reposition,
skip); all aiming is delegated to the engine's classical solver.
Opponent level is sampled per episode; per-level win rates are logged.

Usage:
    .venv/bin/python train_v1.py --max-hours 9.5 --envs 14 --out runs/v1
"""

import argparse
import csv
import os
import shutil
import threading
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn

from hwenv_solver import HWSolverEnv, N_ACTIONS, OBS_DIM


class PolicyNet(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(OBS_DIM, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.pi = nn.Linear(hidden, N_ACTIONS)
        self.v = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.trunk(x)
        return self.pi(h), self.v(h).squeeze(-1)


class EpisodeCollector(threading.Thread):
    def __init__(self, env_id, policy, lock, out, stop_flag, levels, seed):
        super().__init__(daemon=True)
        self.env = HWSolverEnv(levels=levels, seed=f"{seed}-env{env_id}")
        self.policy = policy
        self.lock = lock
        self.out = out
        self.stop_flag = stop_flag

    def run(self):
        while not self.stop_flag.is_set():
            try:
                traj = self.play_episode()
            except Exception as e:
                print(f"[collector] episode failed: {e!r}; recycling env")
                self.env.close()
                time.sleep(1.0)
                continue
            with self.lock:
                self.out.append(traj)

    def play_episode(self):
        obs_l, act_l, logp_l, val_l, rew_l = [], [], [], [], []
        obs = self.env.reset()
        done, info = False, {}
        while not done and not self.stop_flag.is_set():
            with torch.no_grad():
                t = torch.as_tensor(obs).unsqueeze(0)
                logits, value = self.policy(t)
                dist = torch.distributions.Categorical(logits=logits)
                action = dist.sample()
                logp = dist.log_prob(action)
            obs_l.append(obs)
            act_l.append(action.item())
            logp_l.append(logp.item())
            val_l.append(value.item())
            obs, r, done, info = self.env.step(action.item())
            rew_l.append(r)
        return {
            "obs": np.array(obs_l, dtype=np.float32),
            "act": np.array(act_l, dtype=np.int64),
            "logp": np.array(logp_l, dtype=np.float32),
            "val": np.array(val_l, dtype=np.float32),
            "rew": np.array(rew_l, dtype=np.float32),
            "win": bool(info.get("win", False)),
            "level": info.get("level"),
            "enemy_health": info.get("enemy_health"),
            "my_health": info.get("my_health"),
        }


def gae(rew, val, gamma=0.99, lam=0.95):
    adv = np.zeros_like(rew)
    last = 0.0
    for t in reversed(range(len(rew))):
        next_v = val[t + 1] if t + 1 < len(val) else 0.0
        delta = rew[t] + gamma * next_v - val[t]
        last = delta + gamma * lam * last
        adv[t] = last
    return adv, adv + val[: len(rew)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-hours", type=float, default=9.5)
    ap.add_argument("--envs", type=int, default=14)
    ap.add_argument("--levels", default="1,2,3,4,5")
    ap.add_argument("--steps-per-iter", type=int, default=768)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", default="v1run")
    ap.add_argument("--out", default="runs/v1")
    args = ap.parse_args()
    levels = tuple(int(x) for x in args.levels.split(","))

    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(0)
    policy = PolicyNet()
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr)

    lock = threading.Lock()
    stop_flag = threading.Event()
    bank = []
    collectors = [
        EpisodeCollector(i, policy, lock, bank, stop_flag, levels, args.seed)
        for i in range(args.envs)
    ]
    for c in collectors:
        c.start()

    log_path = os.path.join(args.out, "log.csv")
    logf = open(log_path, "a", newline="")
    logw = csv.writer(logf)
    if logf.tell() == 0:
        logw.writerow(["iter", "episodes", "steps", "mean_return", "win_rate",
                       "mean_enemy_dmg", "mean_my_health", "wall_s",
                       "win_l1", "win_l2", "win_l3", "win_l4", "win_l5"])

    t_start = time.time()
    it = 0
    while time.time() - t_start < args.max_hours * 3600:
        t0 = time.time()
        while True:
            with lock:
                steps = sum(len(tr["rew"]) for tr in bank)
            if steps >= args.steps_per_iter:
                break
            if time.time() - t_start > args.max_hours * 3600:
                break
            time.sleep(0.5)
        with lock:
            trajs, bank[:] = bank[:], []
        if not trajs:
            break

        obs = np.concatenate([tr["obs"] for tr in trajs])
        act = np.concatenate([tr["act"] for tr in trajs])
        logp_old = np.concatenate([tr["logp"] for tr in trajs])
        advs, rets = [], []
        for tr in trajs:
            a, r = gae(tr["rew"], tr["val"])
            advs.append(a)
            rets.append(r)
        adv = np.concatenate(advs)
        ret = np.concatenate(rets)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        obs_t = torch.as_tensor(obs)
        act_t = torch.as_tensor(act)
        logp_old_t = torch.as_tensor(logp_old)
        adv_t = torch.as_tensor(adv)
        ret_t = torch.as_tensor(ret)

        for _ in range(4):
            logits, value = policy(obs_t)
            dist = torch.distributions.Categorical(logits=logits)
            logp = dist.log_prob(act_t)
            ratio = torch.exp(logp - logp_old_t)
            pg = -torch.min(ratio * adv_t,
                            torch.clamp(ratio, 0.8, 1.2) * adv_t).mean()
            vloss = ((value - ret_t) ** 2).mean()
            ent = dist.entropy().mean()
            loss = pg + 0.5 * vloss - 0.01 * ent
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            opt.step()

        returns = [tr["rew"].sum() for tr in trajs]
        wins = [tr["win"] for tr in trajs]
        dmg = [100 - tr["enemy_health"] if tr["enemy_health"] is not None else 0
               for tr in trajs]
        myh = [tr["my_health"] if tr["my_health"] is not None else 0
               for tr in trajs]
        by_level = defaultdict(list)
        for tr in trajs:
            if tr["level"]:
                by_level[tr["level"]].append(tr["win"])
        lv = {k: np.mean(v) for k, v in by_level.items()}

        row = [it, len(trajs), len(obs), f"{np.mean(returns):+.2f}",
               f"{np.mean(wins):.2f}", f"{np.mean(dmg):.1f}",
               f"{np.mean(myh):.1f}", f"{time.time() - t0:.0f}"]
        row += [f"{lv.get(l, float('nan')):.2f}" for l in (1, 2, 3, 4, 5)]
        logw.writerow(row)
        logf.flush()
        print(f"iter {it:4d} | eps {len(trajs):3d} steps {len(obs):5d} "
              f"| ret {np.mean(returns):+6.2f} | win {np.mean(wins):.2f} "
              f"| dmg {np.mean(dmg):5.1f} "
              f"| lv " + " ".join(f"{l}:{lv[l]:.2f}" for l in sorted(lv))
              + f" | {time.time() - t0:4.0f}s "
              f"(total {(time.time() - t_start) / 3600:.2f}h)", flush=True)

        torch.save(policy.state_dict(), os.path.join(args.out, "policy.pt"))
        if it % 25 == 0:
            shutil.copy(os.path.join(args.out, "policy.pt"),
                        os.path.join(args.out, f"policy_iter{it:04d}.pt"))
        it += 1

    stop_flag.set()
    torch.save(policy.state_dict(), os.path.join(args.out, "policy_final.pt"))
    for c in collectors:
        c.env.close()
    print(f"done after {it} iters, {(time.time() - t_start) / 3600:.2f}h")


if __name__ == "__main__":
    main()
