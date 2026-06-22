"""
run_policy.py
=============
Load a trained PPO policy and run it in the MuJoCo viewer.
Also shows how to extract raw actions for deployment to real hardware.

Run:
    python run_policy.py --model checkpoints/best/best_model
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"   # fixes OpenMP duplicate-runtime conflict

# CONFIRMED ROOT CAUSE (after extensive isolation testing): torch must be imported
# BEFORE numpy on this machine, not just before mujoco as we originally assumed.
# `import numpy; from stable_baselines3 import PPO` alone reproduces WinError 127 —
# mujoco was never actually the trigger, it just happened to pull in numpy too.
import torch  # noqa: F401 — must come before `import numpy as np` below

import argparse
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from robodog_env import RobodogEnv

# ── XML path ──
# Use the EXACT same value that's in robodog_train.py's XML_PATH — that one is
# confirmed working since training already ran successfully with it. Copy it
# here verbatim rather than guessing a new relative path.
XML_PATH = r"C:\Users\ryans\OneDrive\Desktop\BIG PROJECTS\Robodog\mujoco_xml\robodog.xml"


def run(model_path, norm_path, n_episodes=5, target_vx=0.3, xml_path=XML_PATH):

    if not os.path.isfile(xml_path):
        raise FileNotFoundError(
            f"Could not find MuJoCo XML at: {xml_path!r}\n"
            f"Current working directory: {os.getcwd()!r}\n"
            f"Fix: open robodog_train.py, copy its exact XML_PATH value, "
            f"and paste it into XML_PATH at the top of this file."
        )

    # ── Load environment ──
    env = DummyVecEnv([lambda: RobodogEnv(xml_path=xml_path, target_vx=target_vx)])
    env = VecNormalize.load(norm_path, env)
    env.training = False       # don't update running stats during eval
    env.norm_reward = False    # don't normalize reward during eval

    # ── Load model ──
    model = PPO.load(model_path, env=env)
    print(f"Loaded model from {model_path}")

    for ep in range(n_episodes):
        obs = env.reset()
        done = False
        total_reward = 0
        step = 0

        while not done:
            # ── Get action from policy ──
            # deterministic=True: use the mean action (no exploration noise)
            # This is what you want for deployment.
            action, _ = model.predict(obs, deterministic=True)

            # ── The raw action (before env scaling) ──
            # action is in [-1, 1]. The env multiplies by ACTION_SCALE (0.7 rad)
            # to get actual joint targets. On real hardware, you'd do:
            #   target_rad = action[0] * 0.7
            #   send_to_servo(joint_id, target_rad)
            print(f"  Step {step:4d} | actions (rad): {(action[0] * 0.7).round(3)}")

            obs, reward, done, info = env.step(action)
            total_reward += reward[0]
            step += 1

        print(f"Episode {ep+1}: reward={total_reward:.1f}, steps={step}")

    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="checkpoints/best/best_model")
    parser.add_argument("--norm",  default="checkpoints/vec_normalize.pkl")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--vx", type=float, default=0.3)
    args = parser.parse_args()

    run(args.model, args.norm, args.episodes, args.vx)