"""
run_policy.py
=============
Load a trained PPO policy and evaluate it, printing per-episode diagnostics.

Run:
    python run_policy.py --model checkpoints/best/best_model --norm checkpoints/vec_normalize.pkl
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch  # noqa: F401 — must come before numpy (WinError 127 fix)

import argparse
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from robodog_env import RobodogEnv, RESIDUAL_SCALE

XML_PATH = r"C:\BIG PROJECTS\Robodog\mujoco_xml\robodog.xml"


def run(model_path, norm_path, n_episodes=5, target_vx=0.3, verbose=False):

    if not os.path.isfile(XML_PATH):
        raise FileNotFoundError(
            f"MuJoCo XML not found at: {XML_PATH!r}\n"
            f"CWD: {os.getcwd()!r}"
        )

    # fixed_command pins (lateral=0, forward, yaw) instead of letting the env
    # sample a new random command every CMD_RESAMPLE_S seconds, so this eval
    # run is actually testing --vx.
    vec_env = DummyVecEnv([lambda: RobodogEnv(
        xml_path=XML_PATH, fixed_command=(0.0, target_vx, 0.0))])
    vec_env = VecNormalize.load(norm_path, vec_env)
    vec_env.training = False
    vec_env.norm_reward = False

    model = PPO.load(model_path, env=vec_env)
    print(f"Loaded model from {model_path}")

    raw_env = vec_env.venv.envs[0]   # underlying RobodogEnv, for ground-truth qpos

    for ep in range(n_episodes):
        obs = vec_env.reset()
        start_xy = raw_env.data.qpos[0:2].copy()
        done = False
        total_reward = 0.0
        step = 0
        last_info = None

        while not done:
            action, _ = model.predict(obs, deterministic=True)

            if verbose:
                # The policy's action is now a bounded RESIDUAL on top of the
                # trajectory-generator reference (see robodog_env.py), not the
                # whole joint target — this is the correction only.
                scaled = (action[0] * RESIDUAL_SCALE).round(3)
                print(f"  Step {step:4d} | residual (rad): {scaled}")

            obs, reward, done, info = vec_env.step(action)
            total_reward += float(reward[0])
            last_info = info[0]   # DummyVecEnv wraps info as a list, one per env
            step += 1

        # ── Per-episode summary, using the info keys robodog_env.py actually
        # emits. Note: this robot's legs swing in body Y, not X (see the
        # header in robodog_env.py) so "forward" is lin_vel_body[1], and
        # ground-truth displacement is measured over full world (x, y) rather
        # than assuming a walking axis.
        command  = last_info["command"]
        lin_body = last_info["lin_vel_body"]
        ang_body = last_info["ang_vel_body"]
        net_disp = float(np.linalg.norm(raw_env.data.qpos[0:2] - start_xy))

        print(
            f"Episode {ep+1:2d}: "
            f"reward={total_reward:8.1f}  steps={step}  "
            f"cmd_fwd={command[1]:+.2f}m/s  body_fwd={lin_body[1]:+.3f}m/s  "
            f"body_lat={lin_body[0]:+.3f}m/s  "
            f"cmd_yaw={command[2]:+.2f}rad/s  yaw_rate={ang_body[2]:+.3f}rad/s  "
            f"height={last_info['base_height']:.3f}m  "
            f"net_disp={net_disp:.3f}m"
        )

    vec_env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",    default="checkpoints/best/best_model")
    parser.add_argument("--norm",     default="checkpoints/vec_normalize.pkl")
    parser.add_argument("--episodes", type=int,   default=5)
    parser.add_argument("--vx",       type=float, default=0.3)
    parser.add_argument("--verbose",  action="store_true",
                        help="Print per-step joint actions")
    args = parser.parse_args()

    run(args.model, args.norm, args.episodes, args.vx, verbose=args.verbose)