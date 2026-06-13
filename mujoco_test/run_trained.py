import mujoco.viewer
from stable_baselines3 import PPO
from gym_env import RoboDogEnv

env = RoboDogEnv()

model = PPO.load("robodog_policy")

obs, _ = env.reset()

with mujoco.viewer.launch_passive(env.model, env.data) as viewer:

    while viewer.is_running():

        action, _ = model.predict(obs)

        obs, reward, done, _, _ = env.step(action)

        viewer.sync()

        if done:
            obs, _ = env.reset()