"""
view_policy.py
==============
Opens a live, interactive MuJoCo viewer and runs your trained PPO policy in it,
so you can actually SEE whether the robot walks. Based on the same
mujoco.viewer.launch_passive pattern as your working sinusoidal test script.

Run:
    python view_policy.py --model checkpoints/best/best_model --norm checkpoints/vec_normalize.pkl

Controls (MuJoCo viewer):
    Space       pause/unpause
    Mouse drag  rotate camera
    Scroll      zoom
    Esc / close window  quit
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"   # fixes OpenMP duplicate-runtime conflict

# Must import torch before numpy on this machine — confirmed root cause of the
# WinError 127 / shm.dll issue earlier in this project (numpy, not mujoco, was
# the actual trigger).
import torch  # noqa: F401

import argparse
import time
import numpy as np
import mujoco
import mujoco.viewer
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from robodog_env import RobodogEnv

# ── XML path ──
# Same confirmed-working path used in robodog_train.py and run_policy.py.
XML_PATH = r"C:\Users\ryans\OneDrive\Desktop\BIG PROJECTS\Robodog\mujoco_xml\robodog.xml"


def main(model_path, norm_path, target_vx, xml_path, real_time):

    if not os.path.isfile(xml_path):
        raise FileNotFoundError(
            f"Could not find MuJoCo XML at: {xml_path!r}\n"
            f"Current working directory: {os.getcwd()!r}"
        )

    # ── Build the SAME env wrapper stack used during training ──
    # This matters: VecNormalize was fit on training data. Loading it here
    # ensures observations get normalized identically to training, otherwise
    # the policy receives out-of-distribution inputs and behaves unpredictably.
    vec_env = DummyVecEnv([lambda: RobodogEnv(xml_path=xml_path, target_vx=target_vx)])
    vec_env = VecNormalize.load(norm_path, vec_env)
    vec_env.training = False
    vec_env.norm_reward = False

    # ── Load the trained policy ──
    model = PPO.load(model_path, env=vec_env)
    print(f"Loaded model from {model_path}")

    # ── Grab the underlying RobodogEnv instance + raw MuJoCo model/data ──
    # We step through `vec_env` (so normalization + reward/termination logic
    # matches training exactly), but we render using the raw mujoco model/data
    # objects directly, same as your reference script's viewer.sync() pattern.
    raw_env = vec_env.venv.envs[0]   # the actual RobodogEnv instance
    mj_model = raw_env.model
    mj_data = raw_env.data

    obs = vec_env.reset()
    episode_reward = 0.0
    episode_steps = 0
    episode_num = 1

    print(f"\nEpisode {episode_num} starting...")
    print("Opening viewer — close the window or press Esc to quit.\n")

    with mujoco.viewer.launch_passive(mj_model, mj_data) as viewer:

        while viewer.is_running():
            step_start = time.time()

            # ── Get action from the trained policy ──
            # deterministic=True: use the policy's mean action, no exploration
            # noise. This is the policy's actual best guess, not a sample.
            action, _ = model.predict(obs, deterministic=True)

            # ── Step the SAME env the policy was trained/evaluated in ──
            # This applies action scaling, PD control, reward, and termination
            # exactly as training did — we are not reimplementing the physics
            # loop by hand, just rendering the existing env's internal state.
            obs, reward, done, info = vec_env.step(action)
            episode_reward += reward[0]
            episode_steps += 1

            # ── Sync the viewer to the current physics state ──
            # mj_data is the same object raw_env.step() just mutated, so this
            # shows the actual post-step robot pose, not a stale copy.
            viewer.sync()

            # ── Optional: slow down to real time ──
            # Without this, the sim runs as fast as your CPU allows (likely
            # much faster than real life), which can look like a blur.
            if real_time:
                elapsed = time.time() - step_start
                sim_dt = mj_model.opt.timestep
                sleep_time = sim_dt - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

            if done[0]:
                print(f"Episode {episode_num} ended: "
                      f"reward={episode_reward:.1f}, steps={episode_steps}, "
                      f"final height={mj_data.qpos[2]:.3f}")
                obs = vec_env.reset()
                episode_reward = 0.0
                episode_steps = 0
                episode_num += 1
                print(f"\nEpisode {episode_num} starting...")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="checkpoints/best/best_model")
    parser.add_argument("--norm", default="checkpoints/vec_normalize.pkl")
    parser.add_argument("--vx", type=float, default=0.3)
    parser.add_argument(
        "--fast", action="store_true",
        help="Run as fast as possible instead of real-time playback speed."
    )
    args = parser.parse_args()

    main(
        model_path=args.model,
        norm_path=args.norm,
        target_vx=args.vx,
        xml_path=XML_PATH,
        real_time=not args.fast,
    )