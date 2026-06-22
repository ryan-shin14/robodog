"""
robodog_env.py
==============
A Gymnasium environment for the 4-legged robodog defined in your MuJoCo XML.

Robot structure (from your XML):
  - 1 free-floating base (7 qpos: xyz + quaternion, 6 qvel: lin + ang vel)
  - 4 hips  (hip1–hip4),  hinge joints, range [-45°, 45°]
  - 4 knees (knee1–knee4), hinge joints, range [-45°, 45°]
  - 8 position actuators (one per joint, kp=10, kv=1)
  - 4 foot touch sensors (foot1–foot4)
  - 1 IMU (gyro + accelerometer at imu_site)

Observation space (30 dims):
  [0:3]   base linear velocity  (vx, vy, vz)        — from qvel[0:3]
  [3:6]   base angular velocity (wx, wy, wz)         — from qvel[3:6]
  [6:9]   projected gravity vector (roll/pitch info) — from base quaternion
  [9:17]  joint positions: hip1,knee1,...,hip4,knee4 — 8 values
  [17:25] joint velocities: same order               — 8 values
  [25:29] foot contact flags (0 or 1)               — 4 values (binarized touch)
  [29]    target forward velocity                    — constant scalar (command)

Action space (8 dims):  normalized in [-1, 1]
  Maps to target joint positions via:  target = action * ACTION_SCALE
  Sent directly to MuJoCo position actuators (they do PD internally via kp/kv).

Why position control instead of torque control?
  Your actuators already have kp=10, kv=1 defined in the XML — this is a built-in
  PD controller. We just tell it WHERE to go; MuJoCo computes the torque. This is
  much easier to transfer to real hardware (most servos accept position commands).
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # fixes OpenMP duplicate-runtime conflict

# CONFIRMED ROOT CAUSE (after isolation testing): torch must be imported before
# numpy on this machine, not specifically before mujoco as originally assumed.
# `import numpy; from stable_baselines3 import PPO` alone reproduces WinError 127
# with no mujoco involved — numpy itself triggers the native DLL conflict with
# torch's shm.dll. Importing torch first here, before numpy loads below, avoids it
# regardless of which other library would have pulled numpy in afterward.
try:
    import torch  # noqa: F401
except ImportError:
    pass

import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces


# ─── Constants ───────────────────────────────────────────────────────────────

# How much to scale the [-1,1] policy output into radians.
# Your joints are limited to ±45° = ±0.785 rad. We use 0.7 rad as the scale
# so the policy can reach near the limits but not slam into them.
# ACTION_SCALE — how far the policy's [-1,1] output maps into radians.
#
# REDUCED from 0.7 to 0.45 after diagnosing a "bang-bang" policy: the trained
# policy was driving joints to ±0.7 rad and HOLDING them there for hundreds of
# consecutive steps (confirmed by inspecting printed actions), producing one
# leg stuck fully extended while others barely moved — not a walking gait.
# A smaller range makes extreme, limit-slamming postures physically impossible,
# forcing the policy to find smoother, more moderate joint trajectories.
ACTION_SCALE = 0.45  # radians (was 0.7)

# Target forward speed (m/s). Start small — 0.3 is a gentle walking pace.
TARGET_VX = 0.3

# Episode length in simulation steps. At timestep=0.003s, 1000 steps = 3 seconds.
MAX_STEPS = 1000

# Minimum base height before we call the episode "fallen". 
# From your XML the robot spawns at z=3 (we reset it to ~0.35 above ground).
# The body collision box is size 0.085 in z, centered at z=-0.035 from body origin,
# so body origin should be around 0.3–0.4m when standing.
MIN_HEIGHT = 0.15   # meters — below this = fallen

# Joint indices in qpos / qvel.
# MuJoCo lays out qpos as: [base_xyz(3), base_quat(4), joint_angles(8)]
# and qvel as:              [base_linvel(3), base_angvel(3), joint_vels(8)]
BASE_POS_SLICE  = slice(0, 3)    # xyz in qpos
BASE_QUAT_SLICE = slice(3, 7)    # quaternion (w,x,y,z) in qpos
JOINT_POS_SLICE = slice(7, 15)   # 8 joint angles in qpos
BASE_LINVEL_SLICE = slice(0, 3)  # linear velocity in qvel
BASE_ANGVEL_SLICE = slice(3, 6)  # angular velocity in qvel
JOINT_VEL_SLICE = slice(6, 14)   # 8 joint velocities in qvel

# Sensor indices in data.sensordata (from your XML sensor blocks, in order):
# Block 1: jointpos/hip1, jointpos/knee1, jointvel/hip1, jointvel/knee1, touch/foot1  → [0..4]
# Block 2: jointpos/hip2, jointpos/knee2, jointvel/hip2, jointvel/knee2, touch/foot2  → [5..9]
# Block 3: jointpos/hip3, jointpos/knee3, jointvel/hip3, jointvel/knee3, touch/foot3  → [10..14]
# Block 4: jointpos/hip4, jointpos/knee4, jointvel/hip4, jointvel/knee4, touch/foot4  → [15..19]
# Block 5: gyro(3), accelerometer(3)                                                   → [20..25]
FOOT_SENSOR_INDICES = [4, 9, 14, 19]   # touch sensor for each foot
GYRO_SLICE          = slice(20, 23)
ACCEL_SLICE         = slice(23, 26)

# Reward weights — these are the most important tuning knobs you have.
# Think of them as: "how much do I care about X relative to Y?"
#
# *** CRITICAL BUG FIX (round 3) ***
# Every penalty weight below was previously stored as a NEGATIVE number, and
# multiplied against reward terms (r_lateral, r_yaw, r_height, r_action,
# r_smooth) that were ALSO already negative (e.g. r_action = -sum(action**2)).
# Negative × negative = positive — meaning every single penalty in this
# function has been silently acting as a BONUS since the very first version
# of this file. The robot was rewarded for drifting sideways, spinning,
# deviating from target height, and slamming joints to their limits with
# maximum jerk — exactly the "bang-bang" behavior we diagnosed by watching
# the actual MuJoCo viewer (one leg locked extended, others barely moving).
#
# FIX: all weights below are now POSITIVE magnitudes. The summation in
# _compute_reward() explicitly SUBTRACTS the penalty terms (see "Weighted
# sum" below) instead of relying on a double-negative to do it implicitly.
# This is also just more readable: every number here answers "how much do I
# care", with the +/- sign in the formula doing the actual penalizing.
#
# (Round 1: alive bonus conditional on minimum forward speed, so standing
#  still doesn't pay the bonus. Round 2: forward_vel weight raised so genuine
#  walking dominates over standing-still once the sign bug above is fixed.)
RW = {
    "forward_vel":   4.0,    # reward for matching target forward speed
    "lateral_vel":   0.5,    # PENALTY magnitude for sideways drift
    "yaw_rate":      0.3,    # PENALTY magnitude for spinning in place
    "height":        2.0,    # PENALTY magnitude for body height deviation
    "action_mag":    0.05,   # PENALTY magnitude for large joint commands
    "action_rate":   0.08,   # PENALTY magnitude for jerky motion (smoothness)
    "alive":         0.5,    # bonus for not falling — requires minimum vx
    "foot_contact": 0.1,     # bonus for having feet on the ground
}

# Minimum forward speed (m/s) required to earn the alive bonus.
# Below this, the robot is considered "not really trying to walk" even if upright.
MIN_VX_FOR_ALIVE_BONUS = 0.05


# ─── Quaternion Utility ───────────────────────────────────────────────────────

def quat_to_gravity_vector(quat):
    """
    Convert a quaternion to a projected gravity vector in the body frame.
    
    WHY: The policy can't directly use roll/pitch angles, but it CAN use
    which direction gravity is pulling in the robot's local frame. When
    the robot is upright, this is [0, 0, -1]. When tilted, it reveals the
    lean direction — very useful for balance.
    
    MuJoCo quaternion convention: (w, x, y, z)
    """
    w, x, y, z = quat
    # World gravity direction is [0, 0, -1]. Rotate it into body frame.
    # This is equivalent to: R^T @ [0, 0, -1]
    gx = 2 * (-x*z + w*y) * (-1)        # simplified rotation matrix row
    gy = 2 * (-y*z - w*x) * (-1)
    gz = (1 - 2*(x*x + y*y)) * (-1)
    # Note: the -1 factor comes from gravity pointing down
    # Simpler direct computation:
    gx =  2.0 * (x*z - w*y)
    gy =  2.0 * (y*z + w*x)
    gz = -(1.0 - 2.0*(x*x + y*y))
    return np.array([gx, gy, gz])


# ─── Environment ─────────────────────────────────────────────────────────────

class RobodogEnv(gym.Env):
    """
    MuJoCo Gymnasium environment for the 8-DOF robodog.
    
    The environment follows the standard Gymnasium API:
        obs, info = env.reset()
        obs, reward, terminated, truncated, info = env.step(action)
    
    Terminated = robot fell (height too low or too tilted)
    Truncated  = episode hit MAX_STEPS time limit
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self, xml_path="robodog.xml", render_mode=None, 
                 target_vx=TARGET_VX, enable_domain_rand=False):
        super().__init__()

        # ── Load MuJoCo model ──
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data  = mujoco.MjData(self.model)

        self.render_mode = render_mode
        self.target_vx   = target_vx
        self.enable_domain_rand = enable_domain_rand

        # ── Action space ──
        # 8 joints, each normalized to [-1, 1].
        # The environment scales this to actual radians internally.
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(8,), dtype=np.float32
        )

        # ── Observation space ──
        # 30 values, all roughly in [-5, 5] range after normalization.
        # We use -inf/inf here and rely on the policy network to handle scale.
        obs_dim = 30
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        # ── Internal state ──
        self._step_count  = 0
        self._last_action = np.zeros(8, dtype=np.float32)

        # ── Renderer (optional) ──
        self._renderer = None
        if render_mode == "human":
            self._renderer = mujoco.Renderer(self.model)

        # ── Default joint positions for reset ──
        # A slight crouch — more stable than fully extended legs.
        # Values are in radians. Adjust after you see how your robot stands.
        # Order: hip1, knee1, hip2, knee2, hip3, knee3, hip4, knee4
        self._default_joint_pos = np.array([
             0.2, -0.4,   # front-right: hip slightly forward, knee bent
             0.2, -0.4,   # front-left
             0.2, -0.4,   # rear-right
             0.2, -0.4,   # rear-left
        ], dtype=np.float32)

    # ──────────────────────────────────────────────────────────────────────────
    # RESET
    # ──────────────────────────────────────────────────────────────────────────

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Reset MuJoCo to keyframe zero (clears everything)
        mujoco.mj_resetData(self.model, self.data)

        # ── Set base position ──
        # Your XML spawns at z=3. We move to a reasonable standing height.
        # The floor is at z=0. Body origin should be ~0.35m above floor.
        self.data.qpos[BASE_POS_SLICE] = [0.0, 0.0, 0.35]
        self.data.qpos[BASE_QUAT_SLICE] = [1.0, 0.0, 0.0, 0.0]  # upright

        # ── Set default joint angles ──
        self.data.qpos[JOINT_POS_SLICE] = self._default_joint_pos

        # ── Small random perturbation ──
        # Prevents the policy from memorizing a single starting state.
        # Essential for learning robust balance.
        #
        # BUG FIX: previously this only ran "if seed is not None". stable_baselines3
        # typically only passes a seed on the very first reset() of each env, not on
        # every episode reset during rollout collection — meaning every episode after
        # the first one started from the EXACT same pose, every time. self.np_random
        # is seeded once and persists across resets (Gymnasium manages this for us),
        # so it's always safe to draw from it here regardless of whether a new seed
        # was passed this call.
        self.data.qpos[BASE_POS_SLICE] += self.np_random.uniform(-0.02, 0.02, 3)
        self.data.qpos[JOINT_POS_SLICE] += self.np_random.uniform(-0.05, 0.05, 8)

        # ── Domain randomization ──
        if self.enable_domain_rand:
            self._apply_domain_randomization()

        # ── Forward kinematics to initialize sensors ──
        mujoco.mj_forward(self.model, self.data)

        # ── Reset internal state ──
        self._step_count  = 0
        self._last_action = np.zeros(8, dtype=np.float32)

        return self._get_obs(), {}

    # ──────────────────────────────────────────────────────────────────────────
    # STEP
    # ──────────────────────────────────────────────────────────────────────────

    def step(self, action):
        # ── Clip and scale action ──
        action = np.clip(action, -1.0, 1.0).astype(np.float32)
        target_joint_pos = action * ACTION_SCALE

        # ── Send to actuators ──
        # Your actuators are "position" type — they accept target angles.
        # MuJoCo's PD controller (kp=10, kv=1) converts this to torques internally.
        self.data.ctrl[:] = target_joint_pos

        # ── Step physics ──
        # timestep=0.003s in your XML. We step once per env.step() call.
        # Policy runs at 333Hz — you may want to substep (e.g., 4x) for stability.
        mujoco.mj_step(self.model, self.data)
        self._step_count += 1

        # ── Compute reward ──
        reward = self._compute_reward(action)

        # ── Check termination ──
        terminated = self._is_terminated()
        truncated  = self._step_count >= MAX_STEPS

        # ── Get observation ──
        obs = self._get_obs()

        # ── Update last action ──
        self._last_action = action.copy()

        # ── Info dict (useful for logging) ──
        info = {
            "base_height": self.data.qpos[2],
            "forward_vel": self.data.qvel[0],
            "step": self._step_count,
        }

        return obs, reward, terminated, truncated, info

    # ──────────────────────────────────────────────────────────────────────────
    # OBSERVATION
    # ──────────────────────────────────────────────────────────────────────────

    def _get_obs(self):
        """
        Build the 30-dim observation vector.
        
        DESIGN PHILOSOPHY: Give the policy everything it needs to balance and walk,
        but nothing redundant. We exclude absolute position (x, y, z) because:
          1. The policy should be position-invariant (walk anywhere)
          2. Absolute position drifts and is noisy on real robots
        We DO include velocities (what's happening) and orientation (how tilted).
        """

        # [0:3] Base linear velocity — "how fast am I moving and in which direction?"
        base_linvel = self.data.qvel[BASE_LINVEL_SLICE].copy()

        # [3:6] Base angular velocity — "am I spinning/tilting?"
        base_angvel = self.data.qvel[BASE_ANGVEL_SLICE].copy()

        # [6:9] Projected gravity vector — "which way is down in my body frame?"
        # This encodes roll and pitch implicitly without needing Euler angles.
        quat = self.data.qpos[BASE_QUAT_SLICE]
        gravity_vec = quat_to_gravity_vector(quat)

        # [9:17] Joint positions — "where are my joints right now?"
        joint_pos = self.data.qpos[JOINT_POS_SLICE].copy()

        # [17:25] Joint velocities — "how fast are my joints moving?"
        joint_vel = self.data.qvel[JOINT_VEL_SLICE].copy()

        # [25:29] Foot contact flags — "which feet are on the ground?"
        # We binarize the touch sensor output (0 = no contact, 1 = contact).
        # Threshold > 0.1 filters out tiny contact artifacts.
        foot_contacts = np.array([
            float(self.data.sensordata[i] > 0.1)
            for i in FOOT_SENSOR_INDICES
        ], dtype=np.float32)

        # [29] Target velocity command — "what speed am I trying to achieve?"
        # Including this in obs lets you train a velocity-conditioned policy:
        # same network, different speeds, just change this value.
        target_vel = np.array([self.target_vx], dtype=np.float32)

        obs = np.concatenate([
            base_linvel,    # 3
            base_angvel,    # 3
            gravity_vec,    # 3
            joint_pos,      # 8
            joint_vel,      # 8
            foot_contacts,  # 4
            target_vel,     # 1
        ]).astype(np.float32)

        assert obs.shape == (30,), f"Obs shape mismatch: {obs.shape}"
        return obs

    # ──────────────────────────────────────────────────────────────────────────
    # REWARD
    # ──────────────────────────────────────────────────────────────────────────

    def _compute_reward(self, action):
        """
        Multi-term reward function. Each term has a specific purpose:
        
        POSITIVE terms: things we want the robot to do
        NEGATIVE terms (penalties): things we want the robot to avoid
        
        The weights in RW[] are your main tuning knobs. If the robot:
          - Spins instead of walks → increase yaw_rate penalty
          - Walks but falls → increase height penalty  
          - Walks jerkily → increase action_rate penalty
          - Doesn't move → increase forward_vel weight
        """

        vx = self.data.qvel[0]   # forward velocity (x-axis)
        vy = self.data.qvel[1]   # lateral velocity (y-axis)
        wz = self.data.qvel[5]   # yaw rate (z angular velocity)
        height = self.data.qpos[2]

        # 1. Forward velocity tracking
        # We reward CLOSENESS to target, not absolute speed.
        # exp(-x²) gives 1.0 at perfect match, smoothly drops to 0 as error grows.
        # This is better than abs(vx - target) because it's always positive and smooth.
        vel_error = vx - self.target_vx
        r_forward = np.exp(-4.0 * vel_error**2)  # peaks at 1.0

        # 2. Lateral drift penalty — stay on the straight line
        r_lateral = -abs(vy)

        # 3. Yaw rate penalty — don't spin
        r_yaw = -abs(wz)

        # 4. Height penalty — stay upright at the right height
        # 0.32 is our target standing height (tune based on your robot's geometry)
        r_height = -abs(height - 0.32)

        # 5. Action magnitude penalty — use minimum energy
        r_action = -np.sum(np.square(action))

        # 6. Action rate penalty — smooth out jerky motion
        # This is crucial for sim-to-real: real actuators hate sudden jumps.
        r_smooth = -np.sum(np.square(action - self._last_action))

        # 7. Alive bonus — reward for not falling, BUT only if actually trying to walk.
        # FIX: previously this was an unconditional +1.0 every step, which meant a
        # robot standing perfectly still earned almost the same reward as one walking
        # at the target speed. Now it requires minimum forward speed, so standing
        # still earns 0 here instead of the full bonus.
        r_alive = 1.0 if abs(vx) > MIN_VX_FOR_ALIVE_BONUS else 0.0

        # 8. Foot contact reward — encourage grounded walking (optional)
        foot_contacts = sum(
            self.data.sensordata[i] > 0.1 for i in FOOT_SENSOR_INDICES
        )
        r_foot = float(foot_contacts >= 2)  # reward if ≥2 feet touching ground

        # Weighted sum.
        # r_forward, r_alive, r_foot are positive-good signals → ADD.
        # r_lateral, r_yaw, r_height, r_action, r_smooth are already negative
        # internally (e.g. r_action = -sum(action**2)) → we take their abs()
        # via the underlying formula and SUBTRACT, since RW now stores
        # positive penalty magnitudes. Equivalently: weight * (-quantity).
        reward = (
            RW["forward_vel"]  * r_forward
            - RW["lateral_vel"]  * abs(r_lateral)
            - RW["yaw_rate"]     * abs(r_yaw)
            - RW["height"]       * abs(r_height)
            - RW["action_mag"]   * abs(r_action)
            - RW["action_rate"]  * abs(r_smooth)
            + RW["alive"]        * r_alive
            + RW["foot_contact"] * r_foot
        )

        return float(reward)

    # ──────────────────────────────────────────────────────────────────────────
    # TERMINATION
    # ──────────────────────────────────────────────────────────────────────────

    def _is_terminated(self):
        """
        End the episode early if the robot has clearly fallen.
        Early termination is important — don't waste training time on a
        fallen robot trying to recover. Better to reset and try again.
        """

        height = self.data.qpos[2]

        # Check 1: Body too low (fell over or collapsed)
        if height < MIN_HEIGHT:
            return True

        # Check 2: Body too tilted (check gravity projection)
        # If gz > 0.5, the "down" direction in body frame has a large upward component
        # meaning the robot is more than ~60° tilted
        quat = self.data.qpos[BASE_QUAT_SLICE]
        gravity_vec = quat_to_gravity_vector(quat)
        if gravity_vec[2] > 0.5:  # tilted past ~60°
            return True

        return False

    # ──────────────────────────────────────────────────────────────────────────
    # DOMAIN RANDOMIZATION (for sim-to-real)
    # ──────────────────────────────────────────────────────────────────────────

    def _apply_domain_randomization(self):
        """
        Randomize physics parameters each episode to make the policy robust.
        
        WHY THIS WORKS: If your policy learns to walk with damping anywhere
        from 0.4 to 0.6, it won't be surprised when the real robot has
        slightly different damping than your sim model.
        
        Enable this AFTER you have a working policy. Start with a narrow
        range and widen it as the policy gets more robust.
        """

        rng = self.np_random

        # Randomize joint damping (±20% of nominal 0.5)
        for i in range(self.model.njnt - 1):  # skip free joint
            self.model.dof_damping[i + 6] *= rng.uniform(0.8, 1.2)

        # Randomize mass of base body (±10%)
        self.model.body_mass[1] *= rng.uniform(0.9, 1.1)

        # Randomize friction (affects how much the feet grip the ground)
        self.model.geom_friction[0, 0] *= rng.uniform(0.7, 1.3)  # floor friction

        # Add observation noise (simulates imperfect sensors)
        # Done in _get_obs if you want to apply it there instead

    # ──────────────────────────────────────────────────────────────────────────
    # RENDERING
    # ──────────────────────────────────────────────────────────────────────────

    def render(self):
        if self.render_mode == "human" and self._renderer:
            self._renderer.update_scene(self.data)
            return self._renderer.render()

    def close(self):
        if self._renderer:
            self._renderer.close()