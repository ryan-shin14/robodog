import trimesh
import numpy as np
import os
import sys

def compute_urdf_inertia(mesh_path, real_mass):
    if not os.path.exists(mesh_path):
        raise FileNotFoundError(f"Mesh file not found: {mesh_path}")

    # Load mesh
    mesh = trimesh.load(mesh_path, force='mesh')

    # If still a Scene, merge into single mesh
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(mesh.dump())

    # Ensure watertight
    if not mesh.is_watertight:
        print("⚠ Mesh not watertight. Using convex hull.")
        mesh = mesh.convex_hull

    # IMPORTANT: Use arbitrary density
    mesh.density = 1.0

    computed_mass = mesh.mass
    inertia = mesh.moment_inertia  # about center of mass
    com = mesh.center_mass

    # Scale inertia to match real mass
    scale_factor = real_mass / computed_mass
    inertia_scaled = inertia * scale_factor

    return real_mass, com, inertia_scaled


if __name__ == "__main__":

    mesh_file = "meshes/torso_body_NEW.stl"   # Change if needed
    real_mass = 0.090  

    try:
        mass, com, inertia = compute_urdf_inertia(mesh_file, real_mass)

        print("\n=== URDF INERTIAL BLOCK ===")
        print(f"""
<inertial>
  <origin xyz="{com[0]:.6f} {com[1]:.6f} {com[2]:.6f}" rpy="0 0 0"/>
  <mass value="{mass:.6f}"/>
  <inertia
    ixx="{inertia[0,0]:.8f}"
    ixy="{inertia[0,1]:.8f}"
    ixz="{inertia[0,2]:.8f}"
    iyy="{inertia[1,1]:.8f}"
    iyz="{inertia[1,2]:.8f}"
    izz="{inertia[2,2]:.8f}"/>
</inertial>
""")

    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)
