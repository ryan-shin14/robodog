import mujoco
import mujoco.viewer
import numpy as np

model = mujoco.MjModel.from_xml_path("mujoco_xml/robodog.xml")
data = mujoco.MjData(model)
t = 0

def compute_reward():

    forward_vel = data.qvel[0]
    # contains all velocities of the system
    lateral_vel = data.qvel[1]

    energy = np.sum(np.square(data.ctrl))
    # data.ctrl contains all actuator commands
    # larger actuations get penalized b/c squaring
    # energy computes total actuator effort

    # yaw_rate = data.qvel[5]   # rotation around Z axis

    reward = forward_vel - 0.5*np.square(lateral_vel) - 0.001*energy

    # encourages speed and penalizes inefficient motors

    return reward

def check_termination():

    height = data.qpos[2]
    # contains generalized positions of the robot.

    if height < 0.010:
        return True
    # if height is below 10cm, terminate

    if abs(data.qvel[4]) > 10:   # excessive angular velocity
        return True

    return False

def step(action):

    data.ctrl[:] = action
    mujoco.mj_step(model, data)

    obs = np.concatenate([
        data.qpos,
        data.qvel,
        data.sensordata
    ])

    reward = compute_reward()
    done = check_termination()

    return obs, reward, done


initial_qpos = model.qpos0.copy()

def reset_sim():

    mujoco.mj_resetData(model, data)

    data.qpos[:] = initial_qpos
    data.qvel[:] = 0

    # small random perturbation, domain randomization to prevent overfitting
    data.qpos += np.random.normal(0, 0.01, size=model.nq)

    mujoco.mj_forward(model, data)

    # observation vector
    obs = np.concatenate([
        data.qpos,
        data.qvel,
        data.sensordata
    ])

    return obs


# Reset environment
obs = reset_sim()

with mujoco.viewer.launch_passive(model, data) as viewer:

    while viewer.is_running():

        # Example "policy"
        action = np.zeros(model.nu)

        freq = 0.003

        action[0] = 0.3 * np.sin(freq * t + 2)
        action[1] = 0.3 * np.sin(freq * t + 1)
        action[2] = 0.3 * np.sin(freq * t + 2)
        action[3] = 0.3 * np.sin(freq * t + 1)
        action[4] = 0.3 * np.sin(freq * t + 2)
        action[5] = 0.3 * np.sin(freq * t + 1)
        action[6] = 0.3 * np.sin(freq * t + 2)
        action[7] = 0.3 * np.sin(freq * t + 1)

        # TODO: Print out joint angles for each servo 
        print(data.qpos[2])

        # Run RL step
        obs, reward, done = step(action)

        viewer.sync()

        if done:
            obs = reset_sim()
            
        t += 1