"""
run_policy.py
=============
Load a trained PPO policy and run it in the MuJoCo viewer.
Also shows how to extract raw actions for deployment to real hardware.

Run:
    python run_policy.py --model checkpoints/best/best_model
"""

import argparse
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from robodog_env import RobodogEnv


def run(model_path, norm_path, n_episodes=5, target_vx=0.3):

    # ── Load environment ──
    env = DummyVecEnv([lambda: RobodogEnv(xml_path="robodog.xml", target_vx=target_vx)])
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