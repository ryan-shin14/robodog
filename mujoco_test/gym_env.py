import gymnasium as gym
import mujoco
import numpy as np


class RoboDogEnv(gym.Env):
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path("mujoco_xml/robodog.xml")
        self.data = mujoco.MjData(self.model)

        self.initial_qpos = self.model.qpos0.copy()
        obs_size = self.model.nq + self.model.nv + self.model.nsensordata

        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_size,),
            dtype=np.float32
        )

        self.action_space = gym.spaces.Box(
            low=-1,
            high=1,
            shape=(self.model.nu,),
            dtype=np.float32
        )

        def compute_reward():

            forward_vel = self.data.qvel[0]
            # contains all velocities of the system
            lateral_vel = self.data.qvel[1]

            energy = np.sum(np.square(self.data.ctrl))
            # data.ctrl contains all actuator commands
            # larger actuations get penalized b/c squaring
            # energy computes total actuator effort

            # yaw_rate = data.qvel[5]   # rotation around Z axis

            reward = forward_vel - 0.5*np.square(lateral_vel) - 0.001*energy

            # encourages speed and penalizes inefficient motors

            return reward
        
        def check_termination():

            height = self.data.qpos[2]
            # contains generalized positions of the robot.

            if height < 0.010:
                return True
            # if height is below 10cm, terminate

            if abs(self.data.qvel[4]) > 10:   # excessive angular velocity
                return True

            return False
        
        def _get_obs(self):

            return np.concatenate([
                self.data.qpos,
                self.data.qvel,
                self.data.sensordata
            ])

        def step(self, action):

            self.data.ctrl[:] = action

            mujoco.mj_step(self.model, self.data)

            obs = self._get_obs()

            reward = self.compute_reward()

            done = self.check_termination()

            truncated = False

            return obs, reward, done, truncated, {}
        
        def reset(self, seed=None, options=None):

            mujoco.mj_resetData(self.model, self.data)

            self.data.qpos[:] = self.initial_qpos
            self.data.qvel[:] = 0

            # domain randomization
            self.data.qpos += np.random.normal(0, 0.01, size=self.model.nq)

            mujoco.mj_forward(self.model, self.data)

            obs = self._get_obs()

            return obs, {}
