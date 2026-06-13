"""
URDF Generation Script for Humanoid V2.1 Robot

27 DOF humanoid: waist (1), legs (6x2), arms (7x2)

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


def make_knee_collisions(mass_total=0.641):
    """Generate knee collision geometries (2 boxes + 4 cylinders)."""
    # Proportional masses based on volume approximation
    shapes = [
        # type, origin, rpy, size/radius, length/None, mass_fraction
        ("box", [0, 0.1, -0.016], [0,0,0], [0.054, 0.195, 0.014], 0.551),
        # ("cylinder", [0, 0, -0.016], [0,0,0], 0.027, 0.014, 0.058),
        # ("cylinder", [0, 0.195, -0.016], [0,0,0], 0.027, 0.014, 0.058),
        ("box", [0, 0.1, 0.072], [0,0,0], [0.048, 0.195, 0.008], 0.280),
        # ("cylinder", [0, 0, 0.072], [0,0,0], 0.024, 0.008, 0.026),
        # ("cylinder", [0, 0.195, 0.072], [0,0,0], 0.024, 0.008, 0.026),
    ]
    geoms = []
    for s in shapes:
        if s[0] == "box":
            geoms.append(GeometryData(
                origin=s[1], rpy=s[2], type="box", size=s[3],
                mass=mass_total * s[4], inertia="infer",
                enable_visual=False, enable_collision=True, material="blue"
            ))
        else:
            geoms.append(GeometryData(
                origin=s[1], rpy=s[2], type="cylinder", radius=s[3], length=s[4],
                mass=mass_total * s[5], inertia="infer",
                enable_visual=False, enable_collision=True, material="blue"
            ))
    return geoms


# ============================================================================
# Robot
# ============================================================================

robot = Robot('humanoid_v2', silver, blue, black, purple)

# ============================================================================
# Base Link
# ============================================================================

robot(link_helper('base_link', [
    GeometryData(  # visual mesh
        origin=[0, 0, 0], rpy=[0, 0, 0], type="mesh",
        mesh_filename="meshes/base_link.stl", mesh_scale=[0.001]*3,
        # mesh_filename="meshes/base_link.obj", mesh_scale=[0.001]*3,
        # mass=9.0,
        # inertia_origin=[-0.00699, -0.00011, 0.18254],
        # inertia=np.array([[  0.19293,  2.481e-05,   -0.00434],
        #                 [2.481e-05,    0.17884, -4.591e-05],
        #                 [ -0.00434, -4.591e-05,    0.03526]]),
        mass=9.125,
        inertia_origin=[-0.008, 0.0, 0.183],
        inertia=np.array([[   0.196,  2.54e-05,    -0.004],
                        [2.54e-05,     0.181, -4.65e-05],
                        [  -0.004, -4.65e-05,     0.036]]),
        enable_visual=True, enable_collision=False, material="blue"
    ),
    GeometryData(  # torso collision box
        origin=[0, 0, 0.206], rpy=[0, 0, 0], type="box",
        size=[0.13, 0.18, 0.412], mass=10, inertia="infer",
        enable_visual=False, enable_collision=True, material="black"
    ),
    GeometryData(  # waist motor (disabled collision)
        origin=[0, 0, -0.01805], rpy=[0, 0, 0], type="cylinder",
        radius=0.053, length=0.0361, mass=0.351975, inertia="infer",
        enable_visual=False, enable_collision=False, material="black"
    ),
]))

# ============================================================================
# Waist
# ============================================================================

robot(
    link_helper('waist', [
        GeometryData(
            origin=[0, 0, 0], rpy=[0, 0, 0], type="mesh",
            mesh_filename="meshes/waist.obj", mesh_scale=[0.001]*3,
            # mass=2.393, inertia=np.array([
            # [ 0.005987, -973.289e-09 ,   -0.812e-09 ],
            # [ -973.289e-09,  0.003052,    6090.896e-09 ],
            # [ -0.812e-09,  6090.896e-09,  0.005630 ]
            # ]),
            # inertia_origin=[0, 0, -0.074292], 
            
            # mass=2.24594,
            # inertia_origin=[-2.229e-07, 3.825e-07, -0.07299],
            # inertia=np.array([[   0.00548, -9.663e-07, -1.373e-09],
            #                   [-9.663e-07,    0.00309,  3.471e-08],
            #                   [-1.373e-09,  3.471e-08,      0.005]]),

            mass=2.1883,
            inertia_origin=[-2.475e-07, 3.871e-07, -0.07118],
            inertia=np.array([[   0.00531, -9.663e-07, -2.403e-09],
                            [-9.663e-07,    0.00313,   7.03e-08],
                            [-2.403e-09,   7.03e-08,    0.00463]]),

            material="purple",
            enable_visual=True, enable_collision=False
        ),
        GeometryData(
            origin=[0, 0.039649, -0.0762], rpy=[deg2rad(75), 0, 0],
            type="cylinder", radius=0.053, length=0.042,
            mass=1.2, inertia="infer", material="blue",
            enable_visual=False, enable_collision=True
        ),
        GeometryData(
            origin=[0, -0.039649, -0.0762], rpy=[deg2rad(-75), 0, 0],
            type="cylinder", radius=0.053, length=0.042,
            mass=1.2, inertia="infer", material="blue",
            enable_visual=False, enable_collision=True
        ),
    ]),
    Joint('waist_joint',
        Parent(link='base_link'), Child(link='waist'),
        Origin(xyz=[0, 0, -0.0361], rpy=[0, 0, 0]),
        Axis(xyz=[0, 0, 1]),
        Limit(effort=55, velocity=12.0, lower=-np.pi/2, upper=np.pi/2),
        type='revolute'
    )
)

# ============================================================================
# Legs (L then R)
# ============================================================================

# Shared geometry definitions
HIP_1_COLLISION_ORIGIN = [0.0312 - 0.0612/2, 0, -0.069]
HIP_2_COLLISION_ORIGIN = [0, -0.0945, 0.0287]
HIP_3_COLLISION_ORIGIN = [0.0255 - 0.0555/2, 0, -0.0795]
ANKLE_ROLL_COLLISION_ORIGIN = [-0.1 + 0.0345/2, 0, -0.0255]
FOOT_COLLISION_ORIGIN = [-0.061, 0, 0.076]

# Joint parameters: (xyz, rpy, effort, lower, upper) - for LEFT side
LEG_JOINTS_L = {
    'hip_1': ([0, 0.059946, -0.081628], [deg2rad(75), 0, 0], 55, deg2rad(-105), deg2rad(105)),
    'hip_2': ([0.0287, 0, -0.0691], [deg2rad(90), deg2rad(-75), deg2rad(-90)], 55, deg2rad(-105), deg2rad(30)),
    'hip_3': ([0, -0.1156, 0.0287], [deg2rad(-90), 0, 0], 55, deg2rad(-60), deg2rad(60)),
    'knee': ([0.0255, 0, -0.0795], [deg2rad(-90), 0, deg2rad(90)], 120, -deg2rad(105), deg2rad(105)),
    'ankle_1': ([0, 0.195, 0.0], [0, deg2rad(180), 0], 55, deg2rad(-45), deg2rad(45)),
    'ankle_2': ([-0.1, 0, -0.0255], [deg2rad(-90), 0, deg2rad(-90)], 27, deg2rad(-45), deg2rad(45)),
}

# Mirrored joint parameters for RIGHT side
LEG_JOINTS_R = {
    'hip_1': (mirror_y(*LEG_JOINTS_L['hip_1'][:2]), 55, deg2rad(-105), deg2rad(105)),
    'hip_2': ([0.0287, 0, -0.0691], [deg2rad(90), deg2rad(75), deg2rad(-90)], 55, deg2rad(-30), deg2rad(105)),
    'hip_3': ([0, -0.1156, 0.0287], [deg2rad(-90), deg2rad(180), 0], 55, deg2rad(-60), deg2rad(60)),
    'knee': ([0.0255, 0, -0.0795], [deg2rad(-90), 0, deg2rad(90)], 120, -deg2rad(105), deg2rad(105)),
    'ankle_1': ([0, 0.195, 0.0], [0, deg2rad(180), deg2rad(180)], 55, deg2rad(-45), deg2rad(45)),
    'ankle_2': ([-0.1, 0, -0.0255], [deg2rad(90), 0, deg2rad(90)], 27, deg2rad(-45), deg2rad(45)),
}

# Unpack mirrored tuples
LEG_JOINTS_R['hip_1'] = (*LEG_JOINTS_R['hip_1'][0], *LEG_JOINTS_R['hip_1'][1:])


def add_leg(side):
    """Add leg links and joints for given side ('L' or 'R')."""
    joints = LEG_JOINTS_L if side == 'L' else LEG_JOINTS_R
    s = 'left' if side == 'L' else 'right'

    # hip_1
    hip_1_coll_rpy = [deg2rad(90), deg2rad(-75 if side == 'L' else 75), deg2rad(-90)]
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
                mass=1.194,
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
            Parent(link='waist'), Child(link=f'hip_1_{side}'),
            Origin(xyz=joints['hip_1'][0], rpy=joints['hip_1'][1]),
            Axis(xyz=[0, 0, 1]),
            Limit(effort=joints['hip_1'][2], velocity=12.0,
                  lower=joints['hip_1'][3], upper=joints['hip_1'][4]),
            type='revolute'
        )
    )

    # hip_2 # TODO VERIFY
    robot(
        link_helper(f'hip_2_{side}', [
            GeometryData(
                origin=[0, 0, 0], rpy=[0, 0, 0], type="mesh",
                mesh_filename="meshes/hip_3.obj", mesh_scale=[0.001]*3,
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
                mass=1.18417,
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
        Joint(f'{s}_hip_2_joint',
            Parent(link=f'hip_1_{side}'), Child(link=f'hip_2_{side}'),
            Origin(xyz=joints['hip_2'][0], rpy=joints['hip_2'][1]),
            Axis(xyz=[0, 0, 1]),
            Limit(effort=joints['hip_2'][2], velocity=12.0,
                  lower=joints['hip_2'][3], upper=joints['hip_2'][4]),
            type='revolute'
        )
    )

    # hip_3
    hip_3_coll_rpy = [deg2rad(-90), 0, deg2rad(90 if side == 'L' else -90)]
    robot(
        link_helper(f'hip_3_{side}', [
            GeometryData(
                origin=[0, 0, 0], rpy=[0, 0, 0], type="mesh",
                mesh_filename="meshes/knee-hip_3.obj", mesh_scale=[0.001]*3,
                # inertia=np.array([
                # [ 0.002357, 3948.5e-09 ,   -21989.1e-09 ],
                # [ 3948.5e-09,  0.001899,    -5124.4e-09 ],
                # [ -21989.1e-09,  -5124.4e-09,  0.001615 ]
                # ])*1.796/1.784,
                # inertia_origin=[-0.003387, 0, -0.077121], 
                # mass=1.78, # 1.796
                # inertia_origin=[0.00393, 8.633e-05, -0.07534],
                # inertia=np.array([[  0.00309,  -2.81e-06,  2.849e-05],
                #                 [-2.81e-06,    0.00224, -4.224e-06],
                #                 [2.849e-05, -4.224e-06,    0.00175]]) * 1.78/1.796,
                mass=1.79399,
                inertia_origin=[0.00269, 8.645e-05, -0.07389],
                inertia=np.array([[   0.00335, -3.003e-06,   2.41e-05],
                                [-3.003e-06,    0.00246, -3.999e-06],
                                [  2.41e-05, -3.999e-06,    0.00175]]),
                material="silver",
                enable_visual=True, enable_collision=False
            ),
            GeometryData(
                origin=HIP_3_COLLISION_ORIGIN, rpy=hip_3_coll_rpy,
                type="cylinder", radius=0.06, length=0.0555,
                mass=1.7, inertia="infer", material="black",
                enable_visual=False, enable_collision=True
            ),
        ]),
        Joint(f'{s}_hip_3_joint',
            Parent(link=f'hip_2_{side}'), Child(link=f'hip_3_{side}'),
            Origin(xyz=joints['hip_3'][0], rpy=joints['hip_3'][1]),
            Axis(xyz=[0, 0, 1]),
            Limit(effort=joints['hip_3'][2], velocity=12.0,
                  lower=joints['hip_3'][3], upper=joints['hip_3'][4]),
            type='revolute'
        )
    )

    # knee
    knee_geoms = [
        GeometryData(
            origin=[0, 0, 0], rpy=[0, 0, 0], type="mesh",
            mesh_filename="meshes/shank.obj", mesh_scale=[0.001]*3,
            # mass=0.63,
            # inertia_origin=[3.026e-07, 0.09, 0.02073],
            # inertia=np.array([[ 0.00516, -6.369e-08, -1.297e-08],
            #                 [-6.369e-08,    0.00141,  5.945e-05],
            #                 [-1.297e-08,  5.945e-05,    0.00416]])* 0.63/0.66072,
            mass=0.72539,
            inertia_origin=[8.921e-07, 0.09424, 0.02075],
            inertia=np.array([[   0.00578, -9.155e-08, -2.983e-09],
                            [-9.155e-08,    0.00145,  -1.14e-05],
                            [-2.983e-09,  -1.14e-05,    0.00474]]),
            material="purple",
            enable_visual=True, enable_collision=False
        )
    ] + make_knee_collisions()

    robot(
        link_helper(f'knee_{side}', knee_geoms),
        Joint(f'{s}_knee_joint',
            Parent(link=f'hip_3_{side}'), Child(link=f'knee_{side}'),
            Origin(xyz=joints['knee'][0], rpy=joints['knee'][1]),
            Axis(xyz=[0, 0, 1]),
            Limit(effort=joints['knee'][2], velocity=12.0,
                  lower=joints['knee'][3], upper=joints['knee'][4]),
            type='revolute'
        )
    )

    # ankle_1
    robot(
        link_helper(f'ankle_1_{side}', [
            GeometryData(
                origin=[0, 0, 0], rpy=[0, 0, 0], type="mesh",
                mesh_filename="meshes/ankle_1.obj", mesh_scale=[0.001]*3,
                # mass=1.78,
                # inertia_origin=[-0.03031, -1.959e-05, -0.02466],
                # inertia=np.array([[   0.00144, -3.49e-06, -4.722e-05],
                #                 [ -3.49e-06,   0.00428,  5.019e-07],
                #                 [-4.722e-05, 5.019e-07,    0.00454]]),
                mass=1.75511,
                inertia_origin=[-0.02995, -2.019e-05, -0.02559],
                inertia=np.array([[   0.00139, -3.503e-06, -3.087e-06],
                                [-3.503e-06,    0.00408,  5.346e-07],
                                [-3.087e-06,  5.346e-07,    0.00432]]),
                material="silver",
                enable_visual=True, enable_collision=False
            ),
            GeometryData(  # pitch motor (disabled)
                origin=[0.0, 0.0, -0.031], rpy=[0, 0, 0],
                type="cylinder", radius=0.053, length=0.062,
                mass=0.9, inertia="infer", material="black",
                enable_visual=False, enable_collision=False
            ),
            GeometryData(  # roll motor
                origin=ANKLE_ROLL_COLLISION_ORIGIN, rpy=[0, deg2rad(90), 0],
                type="cylinder", radius=0.044, length=0.0345,
                mass=0.9, inertia="infer", material="black",
                enable_visual=False, enable_collision=True
            ),
        ]),
        Joint(f'{s}_ankle_1_joint',
            Parent(link=f'knee_{side}'), Child(link=f'ankle_1_{side}'),
            Origin(xyz=joints['ankle_1'][0], rpy=joints['ankle_1'][1]),
            Axis(xyz=[0, 0, 1]),
            Limit(effort=joints['ankle_1'][2], velocity=12.0,
                  lower=joints['ankle_1'][3], upper=joints['ankle_1'][4]),
            type='revolute'
        )
    )

    # foot
    robot(
        link_helper(f'foot_{side}', [
            GeometryData(
                origin=[0, 0, 0], rpy=[0, 0, 0], type="mesh",
                mesh_filename="meshes/ankle_2.obj", mesh_scale=[0.001]*3,
                # mass=0.365, 
                # inertia_origin=[-0.03825, 0.0, 0.07324],
                # inertia=np.array([[ 0.00201,     0.0, 3.78e-05],
                #                   [     0.0, 0.00217,      0.0],
                #                   [3.78e-05,     0.0,  0.00041]]),
                mass=0.39055,
                inertia_origin=[-0.03612, 3.329e-05, 0.07084],
                inertia=np.array([[  0.00217,  3.432e-07,  7.391e-05],
                                [3.432e-07,    0.00236, -6.262e-07],
                                [7.391e-05, -6.262e-07,    0.00045]]),
                material="purple",
                enable_visual=True, enable_collision=False
            ),
            GeometryData(
                origin=FOOT_COLLISION_ORIGIN, rpy=[0, 0, 0],
                type="box", size=[0.014, 0.067, 0.187],
                mass=0.365, inertia="infer", material="blue",
                enable_visual=False, enable_collision=True
            ),
        ]),
        Joint(f'{s}_ankle_2_joint',
            Parent(link=f'ankle_1_{side}'), Child(link=f'foot_{side}'),
            Origin(xyz=joints['ankle_2'][0], rpy=joints['ankle_2'][1]),
            Axis(xyz=[0, 0, 1]),
            Limit(effort=joints['ankle_2'][2], velocity=12.0,
                  lower=joints['ankle_2'][3], upper=joints['ankle_2'][4]),
            type='revolute'
        )
    )


# Add legs (L first, then R - maintains joint order)
add_leg('L')
add_leg('R')

# ============================================================================
# Arms (L then R)
# ============================================================================

# Joint parameters for LEFT arm
ARM_JOINTS_L = {
    'shoulder_1': ([0, 0.083, 0.3475], [deg2rad(90), 0, 0], 55, deg2rad(-105), deg2rad(105)),
    'shoulder_2': ([0.02475, 0, -0.09], [0, deg2rad(-90), 0], 27, deg2rad(-90), deg2rad(30)),
    'shoulder_3': ([0, -0.096, 0.02475], [deg2rad(-90), deg2rad(180), 0], 15.5, -np.pi/2, np.pi/2),
    'elbow': ([0.0235, 0, -0.06], [deg2rad(90), 0, deg2rad(-90)], 15.5, deg2rad(-120), deg2rad(120)),
    'wrist_1': ([0, -0.096, 0.0235], [deg2rad(-90), 0, 0], 15.5, -np.pi/2, np.pi/2),
    'wrist_2': ([0.0145, 0, -0.0435], [deg2rad(90), 0, deg2rad(-90)], 12, -np.pi/2, np.pi/2),
    'wrist_3': ([0, -0.10925/2 - 0.04875/2, 0.0145], [deg2rad(0), deg2rad(180), deg2rad(90)], 12, -np.pi/2, np.pi/2),
}

# Joint parameters for RIGHT arm (mirrored)
ARM_JOINTS_R = {
    'shoulder_1': ([0, -0.083, 0.3475], [-deg2rad(90), 0, 0], 55, deg2rad(-105), deg2rad(105)),
    'shoulder_2': ([0.02475, 0, -0.090], [deg2rad(180), deg2rad(90), 0], 27, deg2rad(-30), deg2rad(90)),
    'shoulder_3': ([0, -0.096, 0.02475], [deg2rad(-90), 0, 0], 15.5, -np.pi/2, np.pi/2),
    'elbow': ([0.0235, 0, -0.06], [deg2rad(90), 0, deg2rad(-90)], 15.5, deg2rad(-120), deg2rad(120)),
    'wrist_1': ([0, -0.096, 0.0235], [deg2rad(-90), deg2rad(180), 0], 15.5, -np.pi/2, np.pi/2),
    'wrist_2': ([0.0145, 0, -0.0435], [deg2rad(90), 0, deg2rad(-90)], 12, -np.pi/2, np.pi/2),
    'wrist_3': ([0, -0.10925/2 - 0.04875/2, 0.0145], [deg2rad(0), deg2rad(180), deg2rad(90)], 12, -np.pi/2, np.pi/2),
}


def add_arm(side):
    """Add arm links and joints for given side ('L' or 'R')."""
    joints = ARM_JOINTS_L if side == 'L' else ARM_JOINTS_R
    s = 'left' if side == 'L' else 'right'

    # shoulder_1
    robot(
        link_helper(f'shoulder_1_{side}', [
            GeometryData(
                origin=[0, 0, 0], rpy=[0, 0, 0], type="mesh",
                mesh_filename="meshes/shoulder_2.obj", mesh_scale=[0.001]*3,
                mass=0.851,                 
                # inertia=np.array([
                #     [ 0.001123, -5.505e-09 ,   13294.16e-09 ],
                #     [ -5.505e-09,  0.0009842,    -14.829e-09 ],
                #     [ 13294.16e-09,  -14.829e-09,  0.0005137 ]
                # ])*0.851/0.883, 
                # inertia_origin=[0.001777, 0, -0.081542],
                inertia_origin=[0.00346, -6.051e-07, -0.07725],
                inertia=np.array([[   0.00125, -6.398e-09,  3.555e-05],
                                [-6.398e-09,    0.00112, -1.716e-08],
                                [ 3.555e-05, -1.716e-08,    0.00046]]),           
                material="purple",
                enable_visual=True, enable_collision=False
            ),
            GeometryData(
                origin=[0, 0, -0.090], rpy=[0, deg2rad(90), 0],
                type="cylinder", radius=0.053, length=0.058,
                mass=0.883, inertia="infer", material="silver",
                enable_visual=False, enable_collision=True
            ),
        ]),
        Joint(f'{s}_shoulder_1_joint',
            Parent(link='base_link'), Child(link=f'shoulder_1_{side}'),
            Origin(xyz=joints['shoulder_1'][0], rpy=joints['shoulder_1'][1]),
            Axis(xyz=[0, 0, 1]),
            Limit(effort=joints['shoulder_1'][2], velocity=12.0,
                  lower=joints['shoulder_1'][3], upper=joints['shoulder_1'][4]),
            type='revolute'
        )
    )

    # shoulder_2
    robot(
        link_helper(f'shoulder_2_{side}', [
            GeometryData(
                origin=[0, 0, 0], rpy=[0, 0, 0], type="mesh",
                mesh_filename="meshes/shoulder_3.obj", mesh_scale=[0.001]*3,
                mass=0.62,
                # inertia=np.array([
                #         [ 0.0008555, 1395.764e-09 ,   -2854.66e-09 ],
                #         [ 1395.764e-09,  0.0005805,    12950e-09 ],
                #         [ -2854.66e-09,  12950e-09,  0.0007099 ]
                #     ])*0.62/0.65, 
                # inertia_origin=[0, -0.065324, 0.0246],                
                inertia_origin=[0.00032, -0.0649, 0.02419],
                inertia=np.array([[   0.00083, 1.439e-06, -3.469e-06],
                                [ 1.439e-06,   0.00053,  3.033e-05],
                                [-3.469e-06, 3.033e-05,     0.0007]]),
                material="silver",
                enable_visual=True, enable_collision=False
            ),
            GeometryData(
                origin=[0, -0.078, 0.02475], rpy=[deg2rad(90), 0, 0],
                type="cylinder", radius=0.0785/2, length=0.033,
                mass=0.62, inertia="infer", material="silver",
                enable_visual=False, enable_collision=True
            ),
        ]),
        Joint(f'{s}_shoulder_2_joint',
            Parent(link=f'shoulder_1_{side}'), Child(link=f'shoulder_2_{side}'),
            Origin(xyz=joints['shoulder_2'][0], rpy=joints['shoulder_2'][1]),
            Axis(xyz=[0, 0, 1]),
            Limit(effort=joints['shoulder_2'][2], velocity=12.0,
                  lower=joints['shoulder_2'][3], upper=joints['shoulder_2'][4]),
            type='revolute'
        )
    )

    # shoulder_3
    robot(
        link_helper(f'shoulder_3_{side}', [
            GeometryData(
                origin=[0, 0, 0], rpy=[0, 0, 0], type="mesh",
                mesh_filename="meshes/elbow.obj", mesh_scale=[0.001]*3,
                mass=0.562, # todo verify mass
                # inertia=np.array([
                #         [ 0.0005048, -253.971e-09 ,   10254.738e-09 ],
                #         [ -253.971e-09,  0.000417,    -1611.485e-09 ],
                #         [ 10254.738e-09,  -1611.485e-09,  0.0003307 ]
                #     ])*0.562/0.578, 
                # inertia_origin=[0.00279, -0.000352, -0.056274], 
                inertia_origin=[0.00371, -0.00041, -0.05388],
                inertia=np.array([[   0.00054, -8.239e-07,  1.629e-05],
                                [-8.239e-07,    0.00043, -2.422e-06],
                                [ 1.629e-05, -2.422e-06,    0.00029]]),

                material="purple",
                enable_visual=True, enable_collision=False
            ),
            GeometryData(
                origin=[0, 0, -0.06], rpy=[0, deg2rad(90), 0],
                type="cylinder", radius=0.0785/2, length=0.047,
                mass=0.562, inertia="infer", material="silver",
                enable_visual=False, enable_collision=True
            ),
        ]),
        Joint(f'{s}_shoulder_3_joint',
            Parent(link=f'shoulder_2_{side}'), Child(link=f'shoulder_3_{side}'),
            Origin(xyz=joints['shoulder_3'][0], rpy=joints['shoulder_3'][1]),
            Axis(xyz=[0, 0, 1]),
            Limit(effort=joints['shoulder_3'][2], velocity=12.0,
                  lower=joints['shoulder_3'][3], upper=joints['shoulder_3'][4]),
            type='revolute'
        )
    )

    # elbow
    robot(
        link_helper(f'elbow_{side}', [
            GeometryData(
                origin=[0, 0, 0], rpy=[0, 0, 0], type="mesh",
                mesh_filename="meshes/wrist_1.obj", mesh_scale=[0.001]*3,
                mass=0.6475, 
                # inertia=np.array([
                #         [ 0.0008554, -1387.744e-09 ,   -2740.963e-09 ],
                #         [ -1387.744e-09,  0.0005801,    13895.38e-09 ],
                #         [ -2740.963e-09,  13895.38e-09,  0.0007098 ]
                #     ])*0.6475/0.65, 
                # inertia_origin=[-0.00282, -0.065303, 0.022978],
                inertia_origin=[-0.00032, -0.06405, 0.02251],
                inertia=np.array([[   0.00088, -1.619e-06, -3.094e-06],
                                [-1.619e-06,    0.00055,    3.1e-05],
                                [-3.094e-06,    3.1e-05,    0.00074]]),

                material="silver",
                enable_visual=True, enable_collision=False
            ),
            GeometryData(
                origin=[0, -0.0785, 0.0235], rpy=[deg2rad(90), 0, 0],
                type="cylinder", radius=0.0785/2, length=0.033,
                mass=0.65, inertia="infer", material="silver",
                enable_visual=False, enable_collision=True
            ),
        ]),
        Joint(f'{s}_elbow_joint',
            Parent(link=f'shoulder_3_{side}'), Child(link=f'elbow_{side}'),
            Origin(xyz=joints['elbow'][0], rpy=joints['elbow'][1]),
            Axis(xyz=[0, 0, 1]),
            Limit(effort=joints['elbow'][2], velocity=12.0,
                  lower=joints['elbow'][3], upper=joints['elbow'][4]),
            type='revolute'
        )
    )

    # wrist_1
    robot(
        link_helper(f'wrist_1_{side}', [
            GeometryData(
                origin=[0, 0, 0], rpy=[0, 0, 0], type="mesh",
                mesh_filename="meshes/wrist_2.obj", mesh_scale=[0.001]*3,
                mass=0.3473,
                # inertia=np.array([
                #         [ 0.0002865, 101.181e-09 ,   -3354.054e-09 ],
                #         [ 101.181e-09,  0.0003099,    -73.468e-09 ],
                #         [ -3354.054e-09,  -73.468e-09,  0.0002851 ]
                #     ])*0.3473/0.447, 
                # inertia_origin=[-0.007303, 0, -0.040464],
                inertia_origin=[-0.00439, -1.3e-05, -0.03953],
                inertia=np.array([[    0.0002,  4.935e-08, -9.031e-06],
                                [ 4.935e-08,     0.0002, -7.976e-08],
                                [-9.031e-06, -7.976e-08,    0.00016]]),
                material="purple",
                enable_visual=True, enable_collision=False
            ),
            GeometryData(
                origin=[-0.051/2 + 0.0145, 0, -0.0435], rpy=[0, deg2rad(90), 0],
                type="cylinder", radius=0.057/2, length=0.051,
                mass=0.447, inertia="infer", material="purple",
                enable_visual=False, enable_collision=True
            ),
        ]),
        Joint(f'{s}_wrist_1_joint',
            Parent(link=f'elbow_{side}'), Child(link=f'wrist_1_{side}'),
            Origin(xyz=joints['wrist_1'][0], rpy=joints['wrist_1'][1]),
            Axis(xyz=[0, 0, 1]),
            Limit(effort=joints['wrist_1'][2], velocity=12.0,
                  lower=joints['wrist_1'][3], upper=joints['wrist_1'][4]),
            type='revolute'
        )
    )

    # wrist_2
    robot(
        link_helper(f'wrist_2_{side}', [
            GeometryData(
                origin=[0, 0, 0], rpy=[0, 0, 0], type="mesh",
                mesh_filename="meshes/wrist_3.obj", mesh_scale=[0.001]*3,
                mass=0.322,  # mass not including wrist_3 protection
                # inertia=np.array([
                #         [ 0.0002903, -205.965e-09 ,   -27.546e-09 ],
                #         [ -205.965e-09,  0.0001696,    42156.694e-09 ],
                #         [ -27.546e-09,  42156.694e-09,  0.0002911 ]
                #     ])*0.322/0.338, # scaled inertia
                # inertia_origin=[0, -0.054177, 0.007686],
                inertia_origin=[-3.17e-06, -0.05129, 0.008],
                inertia=np.array([[  0.00028, 2.518e-08,  2.48e-08],
                                [2.518e-08,   0.00013, 5.058e-05],
                                [ 2.48e-08, 5.058e-05,   0.00028]]),
                material="silver",
                enable_visual=True, enable_collision=False
            ),
            GeometryData(
                origin=[0, -0.10925/2, 0.0145], rpy=[deg2rad(90), 0, 0],
                type="cylinder", radius=0.046/2, length=0.04875,
                mass=0.338, inertia="infer", material="silver",
                enable_visual=False, enable_collision=True
            ),
        ]),
        Joint(f'{s}_wrist_2_joint',
            Parent(link=f'wrist_1_{side}'), Child(link=f'wrist_2_{side}'),
            Origin(xyz=joints['wrist_2'][0], rpy=joints['wrist_2'][1]),
            Axis(xyz=[0, 0, 1]),
            Limit(effort=joints['wrist_2'][2], velocity=12.0,
                  lower=joints['wrist_2'][3], upper=joints['wrist_2'][4]),
            type='revolute'
        )
    )

    # wrist_3 (end effector)
    robot(
        link_helper(f'wrist_3_{side}', [
            GeometryData(
                # origin=[0.01, 0, 0], rpy=[0, 0, 0], type="box",size=[0.02, 0.04, 0.04], 
                origin=[0.00, 0, 0], rpy=[0, 0, 0],
                type="mesh", mesh_filename="meshes/end_effector.obj", mesh_scale=[0.001]*3,
                mass=0.018, 
                # inertia="infer",
                inertia_origin=[0.00685, -1.008e-08, 6.938e-10],
                inertia=np.array([[8.389e-06,       0.0,       0.0],
                                [      0.0, 5.201e-06,       0.0],
                                [      0.0,       0.0, 4.902e-06]]),
                material="blue", enable_visual=True, enable_collision=False
            ),
        ]),
        Joint(f'{s}_wrist_3_joint',
            Parent(link=f'wrist_2_{side}'), Child(link=f'wrist_3_{side}'),
            Origin(xyz=joints['wrist_3'][0], rpy=joints['wrist_3'][1]),
            Axis(xyz=[1, 0, 0]),
            Limit(effort=joints['wrist_3'][2], velocity=12.0,
                  lower=joints['wrist_3'][3], upper=joints['wrist_3'][4]),
            type='revolute'
        )
    )


# Add arms (L first, then R - maintains joint order)
add_arm('L')
add_arm('R')

# ============================================================================
# Output
# ============================================================================

script_dir = os.path.dirname(os.path.abspath(__file__))
path = os.path.join(script_dir, "humanoid_v21.urdf")
with open(path, 'w') as f:
    print("Writing URDF to:", path)
    f.write(str(robot))

from urdf_to_mujoco import urdf_to_mujoco
mujoco_path = os.path.join(script_dir, "humanoid_v21.xml")
urdf_to_mujoco(robot, mujoco_path)
