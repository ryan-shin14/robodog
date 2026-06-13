"""
Robodog-Specific URDF → MJCF Converter
Produces meshtest-style MJCF.
"""

import xml.etree.ElementTree as ET
import numpy as np


# ============================================================
# Helpers
# ============================================================

def parse_array(text):
    return [float(x) for x in text.strip().split()]


def format_array(arr):
    return " ".join([f"{x:.8g}" for x in arr])


def euler_to_quat(rpy):
    roll, pitch, yaw = rpy

    cy = np.cos(yaw * 0.5)
    sy = np.sin(yaw * 0.5)
    cp = np.cos(pitch * 0.5)
    sp = np.sin(pitch * 0.5)
    cr = np.cos(roll * 0.5)
    sr = np.sin(roll * 0.5)

    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy

    return [w, x, y, z]


# ============================================================
# Build link tree
# ============================================================

def build_tree(root):
    tree = {}
    children = set()

    for joint in root.findall("joint"):
        parent = joint.find("parent").get("link")
        child = joint.find("child").get("link")

        if parent not in tree:
            tree[parent] = []

        tree[parent].append((child, joint))
        children.add(child)

    return tree, children


# ============================================================
# Geometry Conversion
# ============================================================

def convert_geom(geom_elem, origin_elem, is_collision):
    geom = ET.Element("geom")

    # Explicit meshtest-style settings
    if not is_collision:
        geom.set("contype", "0")
        geom.set("conaffinity", "0")
        geom.set("density", "0")

    pos = [0, 0, 0]
    quat = [1, 0, 0, 0]

    if origin_elem is not None:
        if origin_elem.get("xyz"):
            pos = parse_array(origin_elem.get("xyz"))
        if origin_elem.get("rpy"):
            quat = euler_to_quat(parse_array(origin_elem.get("rpy")))

    if pos != [0, 0, 0]:
        geom.set("pos", format_array(pos))

    if quat != [1, 0, 0, 0]:
        geom.set("quat", format_array(quat))

    for child in geom_elem:

        if child.tag == "box":
            geom.set("type", "box")
            size = parse_array(child.get("size"))
            geom.set("size", format_array([s/2 for s in size]))
            return geom

        if child.tag == "cylinder":
            geom.set("type", "cylinder")
            radius = float(child.get("radius"))
            length = float(child.get("length"))
            geom.set("size", f"{radius} {length/2}")
            return geom

        if child.tag == "mesh":
            geom.set("type", "mesh")
            filename = child.get("filename")
            meshname = filename.replace("meshes/", "").replace(".stl", "").replace(".obj", "")
            geom.set("mesh", meshname)
            return geom

    return None


# ============================================================
# Recursive Body Builder
# ============================================================

def build_body(link_elem, joint_elem, urdf_root, tree):
    body = ET.Element("body")
    link_name = link_elem.get("name")
    body.set("name", link_name)

    # Joint origin defines body transform
    if joint_elem is not None:
        origin = joint_elem.find("origin")
        if origin is not None:
            if origin.get("xyz"):
                body.set("pos", origin.get("xyz"))
            if origin.get("rpy"):
                quat = euler_to_quat(parse_array(origin.get("rpy")))
                body.set("quat", format_array(quat))

    # Inertial
    inertial = link_elem.find("inertial")
    if inertial is not None:
        inert = ET.SubElement(body, "inertial")

        origin = inertial.find("origin")
        pos = [0,0,0]
        if origin is not None and origin.get("xyz"):
            pos = parse_array(origin.get("xyz"))

        inert.set("pos", format_array(pos))
        inert.set("mass", inertial.find("mass").get("value"))

        inertia = inertial.find("inertia")
        ixx = float(inertia.get("ixx"))
        iyy = float(inertia.get("iyy"))
        izz = float(inertia.get("izz"))

        inert.set("diaginertia", format_array([ixx, iyy, izz]))

    # Visual
    for visual in link_elem.findall("visual"):
        geom = convert_geom(
            visual.find("geometry"),
            visual.find("origin"),
            is_collision=False
        )
        if geom is not None:
            body.append(geom)

    # Collision
    for collision in link_elem.findall("collision"):
        geom = convert_geom(
            collision.find("geometry"),
            collision.find("origin"),
            is_collision=True
        )
        if geom is not None:
            body.append(geom)

    # Joint
    if joint_elem is not None:
        if joint_elem.get("type") in ["revolute", "continuous"]:
            mj_joint = ET.SubElement(body, "joint")
            mj_joint.set("type", "hinge")
            mj_joint.set("name", joint_elem.get("name"))

            axis = joint_elem.find("axis")
            if axis is not None:
                mj_joint.set("axis", axis.get("xyz"))

            limit = joint_elem.find("limit")
            if limit is not None and joint_elem.get("type") == "revolute":
                lower = limit.get("lower")
                upper = limit.get("upper")
                mj_joint.set("range", f"{lower} {upper}")

    # Children
    if link_name in tree:
        for child_name, child_joint in tree[link_name]:
            child_link = urdf_root.find(f"./link[@name='{child_name}']")
            child_body = build_body(child_link, child_joint, urdf_root, tree)
            body.append(child_body)

    return body


# ============================================================
# Main Converter
# ============================================================

def robodog_urdf_to_mjcf(robot_obj, output_path):

    urdf_root = ET.fromstring(str(robot_obj))

    mujoco = ET.Element("mujoco")
    mujoco.set("model", "robodog")

    # Compiler
    compiler = ET.SubElement(mujoco, "compiler")
    compiler.set("meshdir", "meshes")
    compiler.set("autolimits", "true")
    compiler.set("angle", "radian")

    # Gravity
    option = ET.SubElement(mujoco, "option")
    option.set("gravity", "0 0 -9.81")

    # Assets
    asset = ET.SubElement(mujoco, "asset")

    # Extract meshes
    meshes_added = set()
    for mesh in urdf_root.findall(".//mesh"):
        filename = mesh.get("filename")
        meshname = filename.replace("meshes/", "").replace(".stl", "").replace(".obj", "")
        if meshname not in meshes_added:
            m = ET.SubElement(asset, "mesh")
            m.set("name", meshname)
            m.set("file", filename.replace("meshes/", ""))
            meshes_added.add(meshname)

    # Worldbody
    worldbody = ET.SubElement(mujoco, "worldbody")

    # Add floor
    floor = ET.SubElement(worldbody, "geom")
    floor.set("type", "plane")
    floor.set("size", "0 0 0.05")

    # Build tree
    tree, children = build_tree(urdf_root)

    # Find root
    root_link = None
    for link in urdf_root.findall("link"):
        if link.get("name") not in children:
            root_link = link
            break

    root_body = build_body(root_link, None, urdf_root, tree)

    # Add freejoint
    freejoint = ET.Element("joint")
    freejoint.set("type", "free")
    root_body.insert(0, freejoint)

    worldbody.append(root_body)

    # Pretty print
    ET.indent(mujoco)
    ET.ElementTree(mujoco).write(output_path, encoding="utf-8", xml_declaration=True)

    print("Robodog MJCF written to:", output_path)


# ============================================================================
# Output
# ============================================================================

import os

script_dir = os.path.dirname(os.path.abspath(__file__))

# Save URDF file (optional, but good for debugging)
urdf_path = os.path.join(script_dir, "robodog_v1.urdf")
with open(urdf_path, "w") as f:
    print("Writing URDF to:", urdf_path)
    f.write(str(robot))   # <-- IMPORTANT

# Generate MJCF using your robodog-specific converter
mujoco_path = os.path.join(script_dir, "robodog.xml")

robodog_urdf_to_mjcf(robot, mujoco_path)

print("MJCF generated at:", mujoco_path)