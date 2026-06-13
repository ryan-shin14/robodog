import mujoco
import mujoco.viewer

model = mujoco.MjModel.from_xml_path("my_robot.urdf")
mujoco.mj_saveLastXML("my_robot.xml", model)