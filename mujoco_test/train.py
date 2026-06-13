from stable_baselines3 import PPO
from gym_env import RoboDogEnv

env = RoboDogEnv()

model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64
)

model.learn(total_timesteps=5_000_000)

model.save("robodog_policy")