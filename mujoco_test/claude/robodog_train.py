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

from robodog_env import RobodogEnv, DEFAULT_XML


# ─── Config ──────────────────────────────────────────────────────────────────

def _find_xml():
    """First existing candidate wins, so the same file runs on the Windows box
    and anywhere else without editing a hardcoded path. Override with the
    ROBODOG_XML environment variable."""
    here = os.path.dirname(os.path.abspath(__file__))
    for p in (os.environ.get("ROBODOG_XML"),
              r"C:\BIG PROJECTS\Robodog\mujoco_xml\robodog.xml",
              DEFAULT_XML,
              os.path.join(here, "mujoco_xml", "robodog.xml")):
        if p and os.path.isfile(p):
            return p
    raise FileNotFoundError(
        "robodog.xml not found. Set ROBODOG_XML to its full path.")


XML_PATH      = _find_xml()
LOG_DIR       = "./logs/"          # tensorboard logs
SAVE_DIR      = "./checkpoints/"   # saved model checkpoints
N_ENVS        = 8                  # parallel environments (use CPU cores you have)
TOTAL_STEPS   = 10_000_000         # 10M steps — start here, may need more
EVAL_FREQ     = 50_000             # evaluate every 50k steps
DOMAIN_RAND   = False              # randomize damping/mass/friction per episode.
                                   # Leave OFF until the policy walks reliably:
                                   # it makes the task harder, and there is no
                                   # point hardening a gait that does not exist
                                   # yet. Turn ON for a sim-to-real transfer run.


# ─── Environment factory ─────────────────────────────────────────────────────

def make_env(rank, seed=0, domain_rand=DOMAIN_RAND):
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

    # ── Discounting ──
    gamma=0.995,            # MUST be read together with the control rate. The
                            # env runs at 83 Hz (dt = 0.012 s), so SB3's default
                            # gamma=0.99 is a 1/(1-g) = 100 step = 1.2 s horizon
                            # — shorter than a few gait cycles, which makes the
                            # value function nearly blind to whether a stride
                            # actually carried the robot anywhere. 0.995 is 200
                            # steps = 2.4 s. Raise this if you raise dt.
    gae_lambda=0.95,        # SB3 default, stated explicitly because it trades
                            # off against gamma and should be tuned with it.

    # ── PPO-specific ──
    clip_range=0.2,         # the "proximal" part — max policy change per update
                            # 0.2 is standard. Lower = more conservative updates.
    ent_coef=0.01,          # entropy bonus — encourages exploration.
                            # 0.01 is the standard default for locomotion tasks.
                            # (0.005 was too low, 0.025 caused std to balloon to
                            # 7.3 — 0.01 is the right middle ground.)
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
    print(f"  Model XML     : {XML_PATH}")
    print(f"  Parallel envs : {N_ENVS}")
    print(f"  Total steps   : {TOTAL_STEPS:,}")
    print(f"  Batch size    : {PPO_KWARGS['n_steps'] * N_ENVS:,} (n_steps * n_envs)")
    print(f"  Domain rand   : {DOMAIN_RAND}")
    print("=" * 60)

    # ── RESUME_FROM ──
    # Fresh start. Old checkpoints are incompatible on BOTH counts: obs_dim is
    # now 40, and the reward was retuned (see robodog_env.py — the previous
    # weights scored standing still and a real trot within 0.01/step of each
    # other, so anything trained under them learned to shuffle). Train from
    # scratch; resuming would only carry that behaviour forward.
    RESUME_FROM = None
    RESUME_VECNORM = None

    # RESUME_FROM = "./checkpoints/best/best_model.zip"
    # RESUME_VECNORM = "./checkpoints/vec_normalize.pkl"

    # ── Create vectorized trainiing environment ──
    train_env = SubprocVecEnv([make_env(i) for i in range(N_ENVS)])

    # ── VecNormalize: running mean/std normalization on obs and rewards ──
    # WHY: Neural networks learn much better when inputs are ~N(0,1).
    # VecNormalize tracks the running mean/std of observations and normalizes
    # them automatically. Also normalizes rewards to keep gradients stable.
    # IMPORTANT: Save the normalizer alongside the model for deployment!
    if RESUME_FROM and RESUME_VECNORM and os.path.isfile(RESUME_VECNORM):
        print(f"Loading matching VecNormalize stats from: {RESUME_VECNORM}\n")
        train_env = VecNormalize.load(RESUME_VECNORM, train_env)
        train_env.training = True        # re-enable stat updates for continued training
        train_env.norm_reward = True
    elif RESUME_FROM:
        print(f"WARNING: RESUME_FROM is set but no matching VecNormalize file "
              f"found at {RESUME_VECNORM!r}. Starting with FRESH normalization "
              f"stats — this will likely cause a mismatch with the loaded "
              f"policy weights. Check the filename/path before trusting results.\n")
        train_env = VecNormalize(
            train_env, norm_obs=True, norm_reward=True,
            clip_obs=10.0, clip_reward=10.0,
        )
    else:
        train_env = VecNormalize(
            train_env, norm_obs=True, norm_reward=True,
            clip_obs=10.0, clip_reward=10.0,
        )

    # ── Create evaluation environment (no reward normalization for clean metrics) ──
    eval_env = SubprocVecEnv([make_env(99)])

    eval_env = VecNormalize(
        eval_env,
        norm_obs=True,
        norm_reward=False,
    )

    # Share the SAME running-stats object rather than copying it: eval must
    # normalize observations exactly the way the policy was trained to expect,
    # and a copy taken here would freeze at the step-0 statistics and drift
    # further from the trainer's every update.
    eval_env.obs_rms = train_env.obs_rms
    eval_env.training = False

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
    # RESUME_FROM (defined earlier, before VecNormalize setup) is for continuing
    # a run whose reward and observation layout MATCH this file. The previous
    # attempt converged to a "rocking" local minimum — small, low-amplitude
    # motion with slow net forward drift instead of a real gait. That was not
    # PPO failing to explore: the reward itself was indifferent, scoring a
    # standing robot 3.75/step against 3.74/step for the fastest reference trot.
    # robodog_env.py now measures that comparison directly (stand 2.96 < slow
    # 3.52 < medium 3.98 < fast 4.30), so the gradient out of the minimum
    # exists. Resuming an old checkpoint would re-import the shuffle.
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
    # KeyboardInterrupt is caught so a run stopped by hand still writes a usable
    # model AND its normalizer. Without this, Ctrl-C on a multi-hour run threw
    # away everything since the last checkpoint, and a policy saved without its
    # matching VecNormalize stats is worthless anyway — the observations it gets
    # at deployment would be scaled differently from the ones it trained on.
    try:
        model.learn(
            total_timesteps=TOTAL_STEPS,
            callback=[checkpoint_cb, eval_cb],
            progress_bar=True,
        )
        print(f"\nTraining complete.")
    except KeyboardInterrupt:
        print("\nInterrupted — saving current model before exit.")
    finally:
        model.save(SAVE_DIR + "robodog_final")
        train_env.save(SAVE_DIR + "vec_normalize.pkl")   # CRITICAL: save normalizer
        print(f"Model saved to {SAVE_DIR}")
        train_env.close()
        eval_env.close()


if __name__ == "__main__":
    main()