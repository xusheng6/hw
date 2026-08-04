"""First training experiment: PPO on the v0 bazooka-duel environment.

Policy: tiny MLP over the 11-dim observation, 45 discrete actions
(9 aim x 5 charge buckets). Opponent: built-in AI at a fixed level.

Usage:
    .venv/bin/python train_ppo.py --iters 60 --envs 8 --opponent 5
"""

import argparse
import csv
import os
import threading
import time

import numpy as np
import torch
import torch.nn as nn

from hwenv import HWEnv, N_ACTIONS, OBS_DIM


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
    """Owns one env; repeatedly plays episodes with the current policy."""

    def __init__(self, env_id, policy, lock, out, stop_flag, opponent, seed):
        super().__init__(daemon=True)
        self.env = HWEnv(opponent_level=opponent, seed=f"{seed}-env{env_id}")
        self.policy = policy
        self.lock = lock
        self.out = out
        self.stop_flag = stop_flag

    def run(self):
        while not self.stop_flag.is_set():
            try:
                traj = self.play_episode()
            except Exception as e:
                # engine hiccup: recycle the env and continue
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
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--opponent", type=int, default=5)
    ap.add_argument("--steps-per-iter", type=int, default=384)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", default="ppo0")
    ap.add_argument("--out", default="runs/v0")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(0)
    policy = PolicyNet()
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr)

    lock = threading.Lock()
    stop_flag = threading.Event()
    bank = []
    collectors = [
        EpisodeCollector(i, policy, lock, bank, stop_flag, args.opponent, args.seed)
        for i in range(args.envs)
    ]
    for c in collectors:
        c.start()

    log_path = os.path.join(args.out, "log.csv")
    logf = open(log_path, "a", newline="")
    logw = csv.writer(logf)
    if logf.tell() == 0:
        logw.writerow(["iter", "episodes", "steps", "mean_return", "win_rate",
                       "mean_enemy_dmg", "suicide_rate", "wall_s"])

    t_start = time.time()
    for it in range(args.iters):
        t0 = time.time()
        # wait until enough fresh steps are banked
        while True:
            with lock:
                steps = sum(len(tr["rew"]) for tr in bank)
            if steps >= args.steps_per_iter:
                break
            time.sleep(0.5)
        with lock:
            trajs, bank[:] = bank[:], []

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

        for _ in range(4):  # ppo epochs
            logits, value = policy(obs_t)
            dist = torch.distributions.Categorical(logits=logits)
            logp = dist.log_prob(act_t)
            ratio = torch.exp(logp - logp_old_t)
            pg = -torch.min(
                ratio * adv_t,
                torch.clamp(ratio, 0.8, 1.2) * adv_t,
            ).mean()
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
        suicides = [
            tr["my_health"] == 0 and (tr["enemy_health"] or 0) >= 95
            for tr in trajs
        ]
        row = [it, len(trajs), len(obs), f"{np.mean(returns):+.2f}",
               f"{np.mean(wins):.2f}", f"{np.mean(dmg):.1f}",
               f"{np.mean(suicides):.2f}", f"{time.time() - t0:.0f}"]
        logw.writerow(row)
        logf.flush()
        print(f"iter {it:3d} | eps {len(trajs):3d} steps {len(obs):4d} "
              f"| ret {np.mean(returns):+6.2f} | win {np.mean(wins):.2f} "
              f"| dmg {np.mean(dmg):5.1f} | suicide {np.mean(suicides):.2f} "
              f"| {time.time() - t0:4.0f}s (total {time.time() - t_start:5.0f}s)")

        torch.save(policy.state_dict(), os.path.join(args.out, "policy.pt"))

    stop_flag.set()
    for c in collectors:
        c.env.close()
    print("done")


if __name__ == "__main__":
    main()
