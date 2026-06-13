import mujoco
import mujoco.viewer
import numpy as np

model = mujoco.MjModel.from_xml_path("mujoco_xml/meshtest.xml")
data = mujoco.MjData(model)

t = 0

with mujoco.viewer.launch_passive(model, data) as viewer:

    while viewer.is_running():

        # Observation vector
        obs = np.concatenate([
        data.qpos,          # joint positions
        data.qvel,          # joint velocities
        data.sensordata     # sensors
        ])
        
        data.ctrl[:] = 0
        # Sets all actuators to 0

        data.ctrl[0] = 0.3*np.sin(0.01*t)
        # Oscillates acutator 0 as a function of sine and time

        mujoco.mj_step(model, data)

        viewer.sync()
        t += 1