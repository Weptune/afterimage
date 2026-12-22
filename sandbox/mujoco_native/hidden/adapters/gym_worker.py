"""Isolated non-MuJoCo Gymnasium worker process for BlackBoxGymAdapter (Task 0).

Runs inside the separate `.venv-gym` (zero MuJoCo installed), strictly exposing ONLY
reset, act, observe, and action_limits over JSON-lines stdio.
"""
from __future__ import annotations

import json
import sys

import gymnasium as gym
import numpy as np


def main() -> None:
    env = None
    step_count = 0
    last_obs = None
    default_seed = 0

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            op = req["op"]
            if op == "make":
                if env is not None:
                    env.close()
                env = gym.make(req["env_id"])
                default_seed = int(req.get("seed", 0))
                obs, _ = env.reset(seed=default_seed)
                last_obs = np.asarray(obs, dtype=np.float64)
                step_count = 0
                low = np.asarray(env.action_space.low, dtype=np.float64).ravel().tolist()
                high = np.asarray(env.action_space.high, dtype=np.float64).ravel().tolist()
                dt = float(getattr(env.unwrapped, "dt", 0.05))
                out = {"ok": True, "low": low, "high": high, "dt": dt, "obs": last_obs.tolist(), "step": step_count}
            elif op == "reset":
                s = default_seed if req.get("seed") is None else int(req["seed"])
                obs, _ = env.reset(seed=s)
                last_obs = np.asarray(obs, dtype=np.float64)
                step_count = 0
                out = {"ok": True, "obs": last_obs.tolist(), "step": step_count, "terminated": False}
            elif op == "act":
                u = np.asarray(req["action"], dtype=np.float32).reshape(env.action_space.shape)
                u = np.clip(u, env.action_space.low, env.action_space.high)
                steps = int(req.get("steps", 1))
                total_rew = 0.0
                terminated = False
                for _ in range(steps):
                    obs, rew, term, trunc, _ = env.step(u)
                    last_obs = np.asarray(obs, dtype=np.float64)
                    total_rew += float(rew)
                    step_count += 1
                    if term or trunc:
                        terminated = True
                        break
                out = {"ok": True, "obs": last_obs.tolist(), "step": step_count, "reward": total_rew, "terminated": terminated}
            elif op == "observe":
                out = {"ok": True, "obs": last_obs.tolist(), "step": step_count}
            else:
                out = {"error": f"Unknown op {op}"}
            sys.stdout.write(json.dumps(out) + "\n")
            sys.stdout.flush()
        except Exception as exc:
            sys.stdout.write(json.dumps({"error": repr(exc)}) + "\n")
            sys.stdout.flush()

    if env is not None:
        env.close()


if __name__ == "__main__":
    main()
