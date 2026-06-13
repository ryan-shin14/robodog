"""
URDF Generation Script for Robodog V1 Robot

8 DOF quadraped: 4 legs, Hips (4), Knees (4)

note that only visual GeometryData are exported to mass/inertia in urdf/mjcf,
collision GeometryData mass is only used to compare inertia.
"""
import numpy as np
import os
from numpy import deg2rad
from odio_urdf import *
from urdf_helper import *


# ============================================================================
# Helpers
# ============================================================================

def mirror_y(xyz, rpy=None):
    """Mirror coordinates across Y=0 plane for right side."""
    xyz_m = [xyz[0], -xyz[1], xyz[2]]
    if rpy is None:
        return xyz_m
    rpy_m = [-rpy[0], rpy[1], -rpy[2]]
    return xyz_m, rpy_m

# ============================================================================
# Robot
# ============================================================================

robot = Robot('robodog_v1', silver, blue, black, purple)

# ============================================================================
# Base Link
# ============================================================================

robot(link_helper('base_link', [
    GeometryData(  # visual mesh
        origin=[0, 0, 0], rpy=[0, 0, 0], type="mesh",
        mesh_filename="meshes/torso_body", mesh_scale=[0.001]*3,
            #   <inertial>
            #   <origin xyz="0.055998 0.099527 -0.007509" rpy="0 0 0"/>
            #   <mass value="0.352000"/>
            #   <inertia
            #     ixx="0.00116503"
            #     ixy="-0.00000000"
            #     ixz="0.00000000"
            #     iyy="0.00050204"
            #     iyz="-0.00000405"
            #     izz="0.00130689"/>
            # </inertial>
        mass=0.352,
        inertia_origin=[0.055998, 0.099527, -0.007509],
        inertia=np.array([[   0.00116503,  -0.00000000,    0.00000000],
                        [-0.00000000,     0.00050204, -0.00000405],
                        [  0.00000000, -0.00000405,     0.00130689]]),
        enable_visual=True, enable_collision=False, material="blue"
    ),
    GeometryData(  # torso collision box
        origin=[0, 0, 0], rpy=[0, 0, 0], type="box",
        size=[0.2, 0.112, 0.085], mass=0.352, inertia="infer",
        enable_visual=False, enable_collision=True, material="blue"
    ),
]))

# ============================================================================
# Legs (L then R)
# ============================================================================

# Shared geometry definitions #TODO
HIP_1_COLLISION_ORIGIN = [0, 0, 0]
HIP_2_COLLISION_ORIGIN = [0, 0, 0]
HIP_3_COLLISION_ORIGIN = [0, 0, 0]
HIP_4_COLLISION_ORIGIN = [0, 0, 0]

# Joint parameters: (xyz, rpy, effort, lower, upper) - for LEG1
LEG_JOINTS_1 = {
    # TODO UPDATE JOINT POSITIONS
    'hip_1': ([0, 0.059946, -0.081628], [deg2rad(75), 0, 0], 2.5, deg2rad(-45), deg2rad(45)),
    'knee_1': ([0.0287, 0, -0.0691], [deg2rad(90), deg2rad(-75), deg2rad(-90)], 2.5, deg2rad(-105), deg2rad(30)),
}

# Mirrored joint parameters for RIGHT side of LEG1, LEG2
LEG_JOINTS_2 = {
   'hip_1': ([0, 0.059946, -0.081628], [deg2rad(75), 0, 0], 2.5, deg2rad(-45), deg2rad(45)),
    'knee_1': ([0.0287, 0, -0.0691], [deg2rad(90), deg2rad(75), deg2rad(-90)], 2.5, deg2rad(-30), deg2rad(105)),
}

#
LEG_JOINTS_3 = {
    'hip_1': ([0, 0.059946, -0.081628], [deg2rad(75), 0, 0], 2.5, deg2rad(-45), deg2rad(45)),
    'knee_1': ([0.0287, 0, -0.0691], [deg2rad(90), deg2rad(-75), deg2rad(-90)], 2.5, deg2rad(-105), deg2rad(30)),
}

# Mirrored joint parameters for RIGHT side of LEG3, LEG4
LEG_JOINTS_4 = {
    'hip_1': ([0, 0.059946, -0.081628], [deg2rad(75), 0, 0], 2.5, deg2rad(-45), deg2rad(45)),
    'knee_1': ([0.0287, 0, -0.0691], [deg2rad(90), deg2rad(75), deg2rad(-90)], 2.5, deg2rad(-30), deg2rad(105)),
}


def add_leg(side):
    """Add leg links and joints"""
    JOINT_MAP = {
        '1': LEG_JOINTS_1,
        '2': LEG_JOINTS_2,
        '3': LEG_JOINTS_3,
        '4': LEG_JOINTS_4,
    }
    joints = JOINT_MAP[side]

    # hip_1
    hip_1_coll_rpy = [deg2rad(90), deg2rad(-75), deg2rad(-90)]
    robot(
        link_helper(f'hip_1_{side}', [
            GeometryData(
                origin=[0, 0, 0], rpy=[0, 0, 0], type="mesh",
                mesh_filename="meshes/hip_2.obj", mesh_scale=[0.001]*3,
                # mass=1.18,  # 1.191
                # inertia_origin=[0.00491, -2.294e-05, -0.06383],
                # inertia=np.array([[   0.00165, -5.901e-07, 2.701e-05],
                #                 [-5.901e-07,    0.00131, 3.613e-08],
                #                 [ 2.701e-05,  3.613e-08,   0.00098]]) * 1.18/1.191,
                mass=0.029,
                # TODO
                inertia_origin=[0.0039, -2.289e-05, -0.06158],
                inertia=np.array([[   0.00177, -5.627e-07,  3.173e-05],
                                [-5.627e-07,    0.00144, -2.543e-08],
                                [ 3.173e-05, -2.543e-08,    0.00096]]),
                enable_visual=True, enable_collision=False
            ),
            GeometryData(
                origin=HIP_1_COLLISION_ORIGIN, rpy=hip_1_coll_rpy,
                type="cylinder", radius=0.053, length=0.0612,
                mass=1.191, inertia="infer", material="black",
                enable_visual=False, enable_collision=True
            ),
        ]),
        Joint(f'{s}_hip_1_joint',
            Parent(link='base_link'), Child(link=f'hip_1_{side}'),
            Origin(xyz=joints['hip_1'][0], rpy=joints['hip_1'][1]),
            Axis(xyz=[0, 0, 1]),
            Limit(effort=joints['hip_1'][2], velocity=12.0,
                  lower=joints['hip_1'][3], upper=joints['hip_1'][4]),
            type='revolute'
        )
    )

    # knee_1 
    robot(
        link_helper(f'knee_1{side}', [
            GeometryData(
                origin=[0, 0, 0], rpy=[0, 0, 0], type="mesh",
                mesh_filename="meshes/bottomleg_1.obj", mesh_scale=[0.001]*3,
                # inertia=np.array([
                # [ 0.001792, -6.7e-09 ,   182.5e-09 ],
                # [ -6.7e-09,  0.001546,    7012.9e-09 ],
                # [ 182.5e-09,  7012.9e-09,  0.001621 ]
                # ])*1.234/1.261,
                # inertia_origin=[0, -0.087895, 0.02864], material="purple",
                # mass=1.22, # 1.234
                # inertia_origin=[4.948e-05, -0.08229, 0.02845],
                # inertia=np.array([[  0.00213, 1.911e-08, 1.809e-07],
                #                 [1.911e-08,   0.00158,   3.4e-05],
                #                 [1.809e-07,   3.4e-05,   0.00194]]) * 1.22/1.234,
                mass=0.094,
                # TODO
                inertia_origin=[0.00025, -0.07657, 0.02832],
                inertia=np.array([[   0.00221, -1.328e-06, -5.105e-06],
                                [-1.328e-06,    0.00147,  6.283e-05],
                                [-5.105e-06,  6.283e-05,    0.00199]]),
                enable_visual=True, enable_collision=False
            ),
            GeometryData(
                origin=HIP_2_COLLISION_ORIGIN, rpy=[deg2rad(-90), 0, 0],
                type="cylinder", radius=0.053, length=0.042,
                mass=1.234, inertia="infer", material="blue",
                enable_visual=False, enable_collision=True
            ),
        ]),
        Joint(f'{s}_knee_1_joint',
            Parent(link=f'hip_1_{side}'), Child(link=f'knee_1_{side}'),
            Origin(xyz=joints['knee_1'][0], rpy=joints['knee_1'][1]),
            Axis(xyz=[0, 0, 1]),
            Limit(effort=joints['knee_1'][2], velocity=12.0,
                  lower=joints['knee_1'][3], upper=joints['knee_1'][4]),
            type='revolute'
        )
    )



# Add legs (L first, then R - maintains joint order)
add_leg('1')
add_leg('2')
add_leg('3')
add_leg('4')

# ============================================================================
# Output
# ============================================================================

script_dir = os.path.dirname(os.path.abspath(__file__))
path = os.path.join(script_dir, "robodog_v1.urdf")
with open(path, 'w') as f:
    print("Writing URDF to:", path)
    f.write(str(robot))

from urdf_to_mujoco import urdf_to_mujoco
mujoco_path = os.path.join(script_dir, "robodog.xml")
urdf_to_mujoco(robot, mujoco_path)
