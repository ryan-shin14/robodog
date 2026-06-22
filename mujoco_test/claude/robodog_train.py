"""
train.py
========
Trains the robodog using PPO from stable-baselines3.

Run:
    python train.py

Requirements:
    pip install stable-baselines3 gymnasium mujoco

PPO (Proximal Policy Optimization) — why we use it:
  - Works great for continuous action spaces (joint angles)
  - "On-policy": learns from fresh experience each update, more stable than off-policy
  - Clipping trick prevents policy updates from being too large (avoids catastrophic forgetting)
  - The standard in locomotion RL (used by ETH, Berkeley, CMU quadruped teams)
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"   # fixes OpenMP duplicate-runtime conflict (torch + numpy/MKL)

import torch  # noqa: F401  — must import torch BEFORE mujoco/gymnasium on Windows.
              # MuJoCo's bundled native DLLs can shadow a dependency that torch's
              # shm.dll needs (WinError 127), but only if MuJoCo loads first.
              # Importing torch here claims its DLLs first and avoids the conflict.

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor

from robodog_env import RobodogEnv


# ─── Config ──────────────────────────────────────────────────────────────────

XML_PATH = r"C:\Users\ryans\OneDrive\Desktop\BIG PROJECTS\Robodog\mujoco_xml\robodog.xml"
LOG_DIR       = "./logs/"          # tensorboard logs
SAVE_DIR      = "./checkpoints/"   # saved model checkpoints
N_ENVS        = 8                  # parallel environments (use CPU cores you have)
TOTAL_STEPS   = 10_000_000         # 10M steps — start here, may need more
EVAL_FREQ     = 50_000             # evaluate every 50k steps


# ─── Environment factory ─────────────────────────────────────────────────────

def make_env(rank, seed=0, domain_rand=False):
    """
    Factory function — creates one copy of the environment.
    SubprocVecEnv calls this N_ENVS times in separate processes.
    
    WHY PARALLEL ENVS: PPO is a batch algorithm. More environments = 
    more diverse experience per update = faster, more stable learning.
    8 envs on a modern CPU is a good starting point.
    """
    def _init():
        env = RobodogEnv(xml_path=XML_PATH, enable_domain_rand=domain_rand)
        env = Monitor(env)   # wraps env to log episode rewards/lengths
        env.reset(seed=seed + rank)
        return env
    return _init


# ─── PPO Hyperparameters ──────────────────────────────────────────────────────
# These are the "knobs" that control how PPO learns.
# The defaults below are a good starting point for locomotion.

PPO_KWARGS = dict(
    # ── Data collection ──
    n_steps=2048,           # steps per env per update. Total batch = n_steps * n_envs = 16384
                            # larger = more stable but slower updates

    # ── Optimization ──
    batch_size=256,         # mini-batch size for gradient updates
    n_epochs=10,            # how many passes over the collected data per update
    learning_rate=3e-4,     # Adam learning rate. Reduce if training is unstable.

    # ── PPO-specific ──
    clip_range=0.2,         # the "proximal" part — max policy change per update
                            # 0.2 is standard. Lower = more conservative updates.
    ent_coef=0.01,          # entropy bonus — encourages exploration
                            # too high = random policy, too low = premature convergence
    vf_coef=0.5,            # value function loss weight

    # ── Network architecture ──
    policy_kwargs=dict(
        net_arch=[256, 256],    # two hidden layers of 256 neurons each
                                # the policy π(a|s) and value V(s) share these layers
                                # larger = more expressive but slower to train
    ),

    # ── Logging ──
    verbose=1,
    tensorboard_log=LOG_DIR,
)


# ─── Main training loop ───────────────────────────────────────────────────────

def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(SAVE_DIR, exist_ok=True)

    print("=" * 60)
    print("  Robodog PPO Training")
    print("=" * 60)
    print(f"  Parallel envs : {N_ENVS}")
    print(f"  Total steps   : {TOTAL_STEPS:,}")
    print(f"  Batch size    : {PPO_KWARGS['n_steps'] * N_ENVS:,} (n_steps * n_envs)")
    print("=" * 60)

    # ── Create vectorized training environment ──
    train_env = SubprocVecEnv([make_env(i) for i in range(N_ENVS)])

    # ── VecNormalize: running mean/std normalization on obs and rewards ──
    # WHY: Neural networks learn much better when inputs are ~N(0,1).
    # VecNormalize tracks the running mean/std of observations and normalizes
    # them automatically. Also normalizes rewards to keep gradients stable.
    # IMPORTANT: Save the normalizer alongside the model for deployment!
    train_env = VecNormalize(
        train_env,
        norm_obs=True,      # normalize observations
        norm_reward=True,   # normalize rewards
        clip_obs=10.0,      # clip normalized obs to [-10, 10]
        clip_reward=10.0,
    )

    # ── Create evaluation environment (no reward normalization for clean metrics) ──
    eval_env = SubprocVecEnv([make_env(99)])
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, training=False)

    # ── Callbacks ──
    checkpoint_cb = CheckpointCallback(
        save_freq=EVAL_FREQ // N_ENVS,
        save_path=SAVE_DIR,
        name_prefix="robodog_ppo",
        save_vecnormalize=True,   # save normalizer stats with checkpoint
    )

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=SAVE_DIR + "best/",
        log_path=LOG_DIR,
        eval_freq=EVAL_FREQ // N_ENVS,
        n_eval_episodes=5,
        deterministic=True,   # no exploration noise during eval
    )

    # ── Create PPO model ──
    #
    # RESUME_FROM: since the reward function and reset() behavior changed after
    # the previous run, the OLD checkpoint optimized for the WRONG objective
    # (standing still). We still load it as a starting point rather than random
    # weights — basic balance/not-falling is still useful — but expect the
    # policy to need real re-learning under the new reward, not just fine-tuning.
    # Set RESUME_FROM = None to train fully from scratch instead.
    RESUME_FROM = None  # e.g. "./checkpoints/robodog_ppo_1850000_steps.zip"

    if RESUME_FROM:
        print(f"Resuming from checkpoint: {RESUME_FROM}\n")
        model = PPO.load(RESUME_FROM, env=train_env)
        # Reset the learning rate schedule / clip range fresh since the reward
        # landscape changed significantly — the old policy needs room to move
        # away from its old (now-wrong) optimum, not just fine-tune around it.
        model.ent_coef = PPO_KWARGS["ent_coef"]
    else:
        model = PPO("MlpPolicy", train_env, **PPO_KWARGS)

    print(f"\nPolicy network:\n{model.policy}\n")
    print("Starting training... (check TensorBoard for live metrics)")
    print(f"  tensorboard --logdir {LOG_DIR}\n")

    # ── Train ──
    model.learn(
        total_timesteps=TOTAL_STEPS,
        callback=[checkpoint_cb, eval_cb],
        progress_bar=True,
    )

    # ── Save final model ──
    model.save(SAVE_DIR + "robodog_final")
    train_env.save(SAVE_DIR + "vec_normalize.pkl")   # CRITICAL: save normalizer
    print(f"\nTraining complete. Model saved to {SAVE_DIR}")


if __name__ == "__main__":
    main()