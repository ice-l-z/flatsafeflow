"""Interactive PyBullet multi-homotopy expert demo (Windows spawn safe)."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

# Allows direct execution from scripts\ without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flatsafeflow.env import PyBulletQuadEnv, generate_scenario
from flatsafeflow.expert import MultiHomotopyExpert


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", default="T2_DynamicCrossing")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--latency-ms", type=float, default=30.0)
    parser.add_argument("--sense-range", type=float, default=9.0)
    args = parser.parse_args()
    scenario = generate_scenario(args.tier, args.seed)
    env = PyBulletQuadEnv(scenario, gui=not args.headless, latency_ms=args.latency_ms,
                          sense_range=args.sense_range)
    expert = MultiHomotopyExpert()
    try:
        env.reset(seed=args.seed)
        plan = None
        for step in range(args.max_steps):
            if env.done:
                break
            if plan is None or step % 5 == 0:
                plan = expert.plan(None, env, env.time)
                env.draw_debug_trajectories(plan.candidates_world, plan.selected_world)
            env.step_trajectory(plan.traj_fn, duration=env.control_dt)
            if not args.headless:
                time.sleep(env.control_dt)
            elif step % 20 == 0:
                print(f"step={step} t={env.elapsed_time:.2f} distance={env._last_goal_dist:.2f} "
                      f"clearance={env.min_clearance:.3f}")
        print(env.telemetry)
    finally:
        env.close()


if __name__ == "__main__":
    main()
