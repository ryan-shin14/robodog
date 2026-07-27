"""
robodog_env.py
==============

Robot structure:
  - 1 free-floating base (7 qpos: xyz + quaternion, 6 qvel: lin + ang vel)
  - 4 hips  (hip1-hip4),  hinge joints, range [-45°, 45°]
  - 4 knees (knee1-knee4), hinge joints, range [-45°, 45°]
  - 8 position actuators (kp=10, kv=1)
  - 4 foot touch sensors
  - 1 IMU (gyro + accelerometer)

Foot layout (+x = forward, +y = left):
  foot1 = front-right, foot2 = front-left
  foot3 = rear-right,  foot4 = rear-left
  Trot diagonal pairs: (foot1,foot4) and (foot2,foot3)

Observation space (34 dims):
  [0:3]   base linear velocity (vx, vy, vz)
  [3:6]   base angular velocity (wx, wy, wz)
  [6:9]   projected gravity vector
  [9:17]  joint positions (hip1,knee1,...,hip4,knee4)
  [17:25] joint velocities
  [25:29] foot contact flags
  [29]    target forward velocity
  [30]    sin(gait_phase)    ← gait clock
  [31]    cos(gait_phase)
  [32]    cos(yaw)           ← heading (NEW in Round 13)
  [33]    sin(yaw)

Action space (8 dims): normalized [-1,1], scaled by ACTION_SCALE.
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

try:
    import torch  # noqa: F401 — must load before numpy on Windows (WinError 127)
except ImportError:
    pass

import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces
from collections import deque


# ─── Constants ────────────────────────────────────────────────────────────────

ACTION_SCALE = 0.50      # radians — reduced from 0.65 (Fix 2: slower gait)
TARGET_VX    = 0.2       # m/s
MAX_STEPS    = 1000
MIN_HEIGHT   = 0.15      # meters

BASE_POS_SLICE    = slice(0, 3)
BASE_QUAT_SLICE   = slice(3, 7)
JOINT_POS_SLICE   = slice(7, 15)
BASE_LINVEL_SLICE = slice(0, 3)
BASE_ANGVEL_SLICE = slice(3, 6)
JOINT_VEL_SLICE   = slice(6, 14)

FOOT_SENSOR_INDICES = [4, 9, 14, 19]
GYRO_SLICE          = slice(20, 23)
ACCEL_SLICE         = slice(23, 26)

DIAG_PAIR_A = (0, 3)   # foot1 (front-right) + foot4 (rear-left)
DIAG_PAIR_B = (1, 2)   # foot2 (front-left)  + foot3 (rear-right)

# ─── Gait Clock ───────────────────────────────────────────────────────────────

TROT_CYCLE_STEPS = 60    # env steps/cycle — raised from 42 (Fix 2)
                          # = 60 * 4 substeps * 0.003s = 0.72s/cycle ≈ 1.4Hz

# Hip reference angles — reduced arc from ±0.30 (Fix 2)
HIP_SWING   =  0.30      # rad — mid-swing (leg forward)
HIP_STANCE  = -0.30      # rad — mid-stance (leg back)

# Knee reference angles
KNEE_STANCE = -0.20      # rad — slight bend, stable support
KNEE_SWING  = -0.45      # rad — lifted for foot clearance (was -0.45)

PHASE_OFFSET_A = 0.0
PHASE_OFFSET_B = np.pi

REF_SCALE_SQ = 0.10 ** 2   # exp(-error/REF_SCALE_SQ): 0.1 rad RMSE → reward ~0.37

# ─── Reward weights ───────────────────────────────────────────────────────────
# All weights are positive magnitudes.
# Positive-good terms are ADDED; penalty terms are SUBTRACTED in _compute_reward.
#
# Round 13 changes vs Round 12:
#   + heading (2.0) — new absolute-yaw penalty (Fix 1)
#   ^ yaw_rate 1.2 → 2.0 — stronger rate penalty to catch early turning
#   ^ lateral_vel 1.5 → 2.0 — stronger lateral penalty
#   (forward_vel, net_displacement, gait terms unchanged)

RW = {
    "forward_vel":        5.0,
    "net_displacement":   3.0,
    "lateral_vel":        2.0,   # raised from 1.5, PENALTY
    "yaw_rate":           2.0,   # raised from 1.2, PENALTY
    "heading":            2.0,   # NEW — absolute yaw penalty
    "height":             2.5,
    "action_mag":         0.05,
    "action_rate":        1.0,
    "alive":              0.5,
    "gait_symmetry":      0.3,
    "reference_tracking": 1.5,
}

DISPLACEMENT_WINDOW    = 25
MIN_VX_FOR_ALIVE_BONUS = 0.15


# ─── Utilities ────────────────────────────────────────────────────────────────

def quat_to_gravity_vector(quat):
    w, x, y, z = quat
    gx =  2.0 * (x*z - w*y)
    gy =  2.0 * (y*z + w*x)
    gz = -(1.0 - 2.0*(x*x + y*y))
    return np.array([gx, gy, gz])


def quat_to_yaw(quat):
    """Extract yaw (heading) from MuJoCo quaternion (w,x,y,z). Returns [-π, π]."""
    w, x, y, z = quat
    siny_cosp = 2.0 * (w*z + x*y)
    cosy_cosp = 1.0 - 2.0 * (y*y + z*z)
    return np.arctan2(siny_cosp, cosy_cosp)


def body_frame_velocity(vx_world, vy_world, yaw):
    """Rotate world-frame planar velocity into robot heading frame."""
    forward = vx_world * np.cos(yaw) + vy_world * np.sin(yaw)
    lateral = -vx_world * np.sin(yaw) + vy_world * np.cos(yaw)
    return forward, lateral


# ─── Environment ──────────────────────────────────────────────────────────────

class RobodogEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self, xml_path="robodog.xml", render_mode=None,
                 target_vx=TARGET_VX, enable_domain_rand=False):
        super().__init__()

        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data  = mujoco.MjData(self.model)

        # Print actuator force ranges so we can verify XML loaded correctly
        actuator_names = [
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
            for i in range(self.model.nu)
        ]
        force_ranges = {
            name: self.model.actuator_forcerange[i, 1]
            for i, name in enumerate(actuator_names)
            if name is not None
        }
        print(f"Actuator forcerange read from loaded XML: {force_ranges}")

        self.render_mode        = render_mode
        self.target_vx          = target_vx
        self.enable_domain_rand = enable_domain_rand

        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(8,), dtype=np.float32
        )
        # obs_dim = 34: 30 base + 2 gait clock + 2 heading
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(34,), dtype=np.float32
        )

        self._step_count  = 0
        self._last_action = np.zeros(8, dtype=np.float32)
        self._start_x     = 0.0
        self._phase       = 0.0
        self._x_history   = deque(maxlen=DISPLACEMENT_WINDOW)

        self._renderer = None
        if render_mode == "human":
            self._renderer = mujoco.Renderer(self.model)

        self._default_joint_pos = np.array([
             0.2, -0.4,
             0.2, -0.4,
             0.2, -0.4,
             0.2, -0.4,
        ], dtype=np.float32)

    # ── Reference State Initialization helpers ────────────────────────────────

    def _ref_joints_at_phase(self, phase):
        """
        Compute the 8 reference joint angles for the trot template at a given
        gait clock phase. Same formula as _compute_reward's reference_tracking
        term — kept here as a standalone method so reset() can call it without
        duplicating the math.

        Joint order: hip1, knee1, hip2, knee2, hip3, knee3, hip4, knee4
          Pair A (hip1,knee1,hip4,knee4): indices 0,1,6,7 — phase offset 0
          Pair B (hip2,knee2,hip3,knee3): indices 2,3,4,5 — antiphase (π)
        """
        t_a = 0.5 * (1.0 + np.sin(phase + PHASE_OFFSET_A))
        t_b = 0.5 * (1.0 + np.sin(phase + PHASE_OFFSET_B))

        hip_a  = HIP_STANCE  + (HIP_SWING  - HIP_STANCE)  * t_a
        knee_a = KNEE_STANCE + (KNEE_SWING - KNEE_STANCE) * t_a
        hip_b  = HIP_STANCE  + (HIP_SWING  - HIP_STANCE)  * t_b
        knee_b = KNEE_STANCE + (KNEE_SWING - KNEE_STANCE) * t_b

        return np.array([
            hip_a, knee_a,   # hip1, knee1 (Pair A)
            hip_b, knee_b,   # hip2, knee2 (Pair B)
            hip_b, knee_b,   # hip3, knee3 (Pair B)
            hip_a, knee_a,   # hip4, knee4 (Pair A)
        ], dtype=np.float32)

    def _ref_joint_vels_at_phase(self, phase):
        """
        Estimate joint velocities as the time derivative of the reference
        trajectory at the given phase.

        d/dφ [HIP_STANCE + (HIP_SWING-HIP_STANCE)*0.5*(1+sin(φ))]
          = (HIP_SWING-HIP_STANCE)*0.5*cos(φ)

        Multiply by dφ/dt = 2π / (TROT_CYCLE_STEPS * effective_dt) to get rad/s.
        effective_dt = 4 substeps * model.opt.timestep (= 4 * 0.003 = 0.012s)
        """
        effective_dt = 4 * self.model.opt.timestep
        dphi_dt = 2 * np.pi / (TROT_CYCLE_STEPS * effective_dt)

        dta_dphi = 0.5 * np.cos(phase + PHASE_OFFSET_A)
        dtb_dphi = 0.5 * np.cos(phase + PHASE_OFFSET_B)

        dhip_a  = (HIP_SWING  - HIP_STANCE)  * dta_dphi * dphi_dt
        dknee_a = (KNEE_SWING - KNEE_STANCE) * dta_dphi * dphi_dt
        dhip_b  = (HIP_SWING  - HIP_STANCE)  * dtb_dphi * dphi_dt
        dknee_b = (KNEE_SWING - KNEE_STANCE) * dtb_dphi * dphi_dt

        return np.array([
            dhip_a, dknee_a,
            dhip_b, dknee_b,
            dhip_b, dknee_b,
            dhip_a, dknee_a,
        ], dtype=np.float32)

    # ── Reset ─────────────────────────────────────────────────────────────────

    def reset(self, seed=None, options=None):
        """
        Reference State Initialization (RSI):

        Rather than always starting from the same standing crouch, we pick a
        random point in the trot cycle and initialize joint positions AND
        velocities to match the reference trajectory at that phase. This biases
        exploration toward the gait template from the very first step of each
        episode, rather than requiring the policy to first discover how to
        transition from a standing pose into a trot every time.

        WHY RSI HELPS:
          With a fixed starting pose, the first ~100 steps of every episode are
          spent transitioning from standing into whatever motion the policy has
          learned — this is wasted training data that doesn't reflect the gait
          regime at all. With RSI, every episode starts mid-stride, so the
          policy gets much more dense training signal in the part of state space
          that actually matters for learning a trot. This is especially useful
          when combined with reference_tracking: if the policy has to match the
          template, it should also start AT the template rather than having to
          find it from a cold start each episode.

        SMALL PERTURBATION is added on top of the reference pose so the policy
        learns to recover from imperfect states, not just track an ideal
        trajectory exactly.
        """
        super().reset(seed=seed)

        mujoco.mj_resetData(self.model, self.data)

        # ── Pick random phase and compute matching reference state ──
        phase = self.np_random.uniform(0.0, 2 * np.pi)
        ref_pos = self._ref_joints_at_phase(phase)
        ref_vel = self._ref_joint_vels_at_phase(phase)

        # ── Base position and orientation ──
        self.data.qpos[BASE_POS_SLICE]  = [0.0, 0.0, 0.35]
        self.data.qpos[BASE_QUAT_SLICE] = [1.0, 0.0, 0.0, 0.0]

        # ── Joint positions: reference pose + small noise ──
        # Noise is smaller than before (±0.03 vs ±0.05) since we're already
        # starting from a varied reference state across episodes; too much
        # noise would undermine the RSI benefit by pushing joints far from
        # the reference template immediately.
        self.data.qpos[JOINT_POS_SLICE] = (
            ref_pos + self.np_random.uniform(-0.03, 0.03, 8)
        )

        # ── Joint velocities: reference velocity + small noise ──
        # Initializing velocities to match the reference prevents the physics
        # engine from generating large contact impulses at the first step
        # (which would happen if positions imply mid-swing but velocities
        # are zero, creating an unphysical discontinuity).
        self.data.qvel[JOINT_VEL_SLICE] = (
            ref_vel + self.np_random.uniform(-0.1, 0.1, 8)
        )

        # ── Small base position perturbation ──
        self.data.qpos[BASE_POS_SLICE] += self.np_random.uniform(-0.02, 0.02, 3)

        if self.enable_domain_rand:
            self._apply_domain_randomization()

        mujoco.mj_forward(self.model, self.data)

        # ── Internal state ──
        self._step_count  = 0
        self._last_action = ref_pos / ACTION_SCALE   # initialize last_action to
                                                      # the reference-matched command
                                                      # so action_rate penalty doesn't
                                                      # spike on the first step
        self._start_x     = float(self.data.qpos[0])
        self._phase       = phase   # clock matches physical state

        self._x_history.clear()
        self._x_history.append(self._start_x)

        return self._get_obs(), {}

    # ── Step ──────────────────────────────────────────────────────────────────

    def step(self, action):
        action = np.clip(action, -1.0, 1.0).astype(np.float32)
        self.data.ctrl[:] = action * ACTION_SCALE

        for _ in range(4):
            mujoco.mj_step(self.model, self.data)
        self._step_count += 1

        self._phase = (self._phase + 2 * np.pi / TROT_CYCLE_STEPS) % (2 * np.pi)
        self._x_history.append(float(self.data.qpos[0]))

        reward     = self._compute_reward(action)
        terminated = self._is_terminated()
        truncated  = self._step_count >= MAX_STEPS
        obs        = self._get_obs()

        self._last_action = action.copy()

        yaw = quat_to_yaw(self.data.qpos[BASE_QUAT_SLICE])
        body_fwd, body_lat = body_frame_velocity(
            self.data.qvel[0], self.data.qvel[1], yaw
        )
        info = {
            "base_height":            float(self.data.qpos[2]),
            "forward_vel":            float(self.data.qvel[0]),
            "net_displacement_x":     float(self.data.qpos[0] - self._start_x),
            "yaw_deg":                float(np.degrees(yaw)),
            "body_frame_forward_vel": float(body_fwd),
            "body_frame_lateral_vel": float(body_lat),
            "step":                   self._step_count,
        }

        return obs, reward, terminated, truncated, info

    # ── Observation ───────────────────────────────────────────────────────────

    def _get_obs(self):
        base_linvel  = self.data.qvel[BASE_LINVEL_SLICE].copy()
        base_angvel  = self.data.qvel[BASE_ANGVEL_SLICE].copy()
        gravity_vec  = quat_to_gravity_vector(self.data.qpos[BASE_QUAT_SLICE])
        joint_pos    = self.data.qpos[JOINT_POS_SLICE].copy()
        joint_vel    = self.data.qvel[JOINT_VEL_SLICE].copy()
        foot_contacts = np.array([
            float(self.data.sensordata[i] > 0.1)
            for i in FOOT_SENSOR_INDICES
        ], dtype=np.float32)
        target_vel   = np.array([self.target_vx], dtype=np.float32)

        # Gait clock — sin/cos encoding so phase is continuous at 0/2π boundary
        gait_phase   = np.array([
            np.sin(self._phase),
            np.cos(self._phase),
        ], dtype=np.float32)

        # Heading — cos/sin of yaw so the policy sees its own heading (Fix 1)
        yaw          = quat_to_yaw(self.data.qpos[BASE_QUAT_SLICE])
        heading_obs  = np.array([
            np.cos(yaw),
            np.sin(yaw),
        ], dtype=np.float32)

        obs = np.concatenate([
            base_linvel,    # 3   [0:3]
            base_angvel,    # 3   [3:6]
            gravity_vec,    # 3   [6:9]
            joint_pos,      # 8   [9:17]
            joint_vel,      # 8   [17:25]
            foot_contacts,  # 4   [25:29]
            target_vel,     # 1   [29]
            gait_phase,     # 2   [30:32]
            heading_obs,    # 2   [32:34]  ← NEW
        ]).astype(np.float32)

        assert obs.shape == (34,), f"Obs shape mismatch: {obs.shape}"
        return obs

    # ── Reward ────────────────────────────────────────────────────────────────

    def _compute_reward(self, action):
        vx     = self.data.qvel[0]
        vy     = self.data.qvel[1]
        wz     = self.data.qvel[5]
        height = self.data.qpos[2]
        yaw    = quat_to_yaw(self.data.qpos[BASE_QUAT_SLICE])

        # 1. Forward velocity tracking
        r_forward = np.exp(-4.0 * (vx - self.target_vx) ** 2)

        # 2. Net displacement over rolling window
        if len(self._x_history) >= DISPLACEMENT_WINDOW:
            actual   = self._x_history[-1] - self._x_history[0]
            expected = self.target_vx * (4 * self.model.opt.timestep) * DISPLACEMENT_WINDOW
            disp_err = (actual - expected) / (abs(expected) + 1e-6)
            r_net_displacement = np.exp(-2.0 * disp_err ** 2)
        else:
            r_net_displacement = 0.0

        # 3. Lateral drift penalty
        r_lateral = -abs(vy)

        # 4. Yaw rate penalty (active turning)
        r_yaw = -abs(wz)

        # 5. Heading penalty — absolute deviation from world +x (Fix 1)
        # Fires continuously once the robot has turned, not just while turning.
        # r_heading is in [-π, 0]; -abs(yaw) = 0 when facing +x, -π when reversed.
        r_heading = -abs(yaw)

        # 6. Height penalty
        r_height = -abs(height - 0.32)

        # 7. Action magnitude penalty
        r_action = -np.sum(np.square(action))

        # 8. Action rate penalty (smoothness / anti-trembling)
        r_smooth = -np.sum(np.square(action - self._last_action))

        # 9. Alive bonus (requires real forward motion)
        r_alive = 1.0 if abs(vx) > MIN_VX_FOR_ALIVE_BONUS else 0.0

        # 10. Gait symmetry — diagonal pairs alternate (trot pattern)
        foot_contacts = np.array([
            self.data.sensordata[i] > 0.1
            for i in FOOT_SENSOR_INDICES
        ])
        pair_a_down = bool(foot_contacts[DIAG_PAIR_A[0]]) and bool(foot_contacts[DIAG_PAIR_A[1]])
        pair_a_up   = (not foot_contacts[DIAG_PAIR_A[0]]) and (not foot_contacts[DIAG_PAIR_A[1]])
        pair_b_down = bool(foot_contacts[DIAG_PAIR_B[0]]) and bool(foot_contacts[DIAG_PAIR_B[1]])
        pair_b_up   = (not foot_contacts[DIAG_PAIR_B[0]]) and (not foot_contacts[DIAG_PAIR_B[1]])
        pairs_alternating = (pair_a_down and pair_b_up) or (pair_a_up and pair_b_down)
        r_gait = 1.0 if (
            (pair_a_down or pair_a_up) and
            (pair_b_down or pair_b_up) and
            pairs_alternating
        ) else 0.0

        # 11. Reference tracking — phase-matched sinusoidal trot template
        phase_a = self._phase + PHASE_OFFSET_A
        phase_b = self._phase + PHASE_OFFSET_B

        t_a = 0.5 * (1.0 + np.sin(phase_a))
        t_b = 0.5 * (1.0 + np.sin(phase_b))

        ref_joints = np.array([
            HIP_STANCE  + (HIP_SWING  - HIP_STANCE)  * t_a,   # hip1  (Pair A)
            KNEE_STANCE + (KNEE_SWING - KNEE_STANCE) * t_a,   # knee1 (Pair A)
            HIP_STANCE  + (HIP_SWING  - HIP_STANCE)  * t_b,   # hip2  (Pair B)
            KNEE_STANCE + (KNEE_SWING - KNEE_STANCE) * t_b,   # knee2 (Pair B)
            HIP_STANCE  + (HIP_SWING  - HIP_STANCE)  * t_b,   # hip3  (Pair B)
            KNEE_STANCE + (KNEE_SWING - KNEE_STANCE) * t_b,   # knee3 (Pair B)
            HIP_STANCE  + (HIP_SWING  - HIP_STANCE)  * t_a,   # hip4  (Pair A)
            KNEE_STANCE + (KNEE_SWING - KNEE_STANCE) * t_a,   # knee4 (Pair A)
        ])

        joint_error  = np.mean(np.square(self.data.qpos[JOINT_POS_SLICE] - ref_joints))
        r_reference_raw = np.exp(-joint_error / REF_SCALE_SQ)

        # Couple reference tracking to forward velocity: only reward trot
        # template matching when the robot is also actually moving forward.
        # Prevents the policy from earning reference_tracking reward by
        # performing a perfect trot motion while standing in place.
        r_reference = r_reference_raw * (0.5 + 0.5 * r_forward)

        reward = (
              RW["forward_vel"]         * r_forward
            + RW["net_displacement"]    * r_net_displacement
            - RW["lateral_vel"]         * abs(r_lateral)
            - RW["yaw_rate"]            * abs(r_yaw)
            - RW["heading"]             * abs(r_heading)
            - RW["height"]              * abs(r_height)
            - RW["action_mag"]          * abs(r_action)
            - RW["action_rate"]         * abs(r_smooth)
            + RW["alive"]               * r_alive
            + RW["gait_symmetry"]       * r_gait
            + RW["reference_tracking"]  * r_reference
        )

        return float(reward)

    # ── Termination ───────────────────────────────────────────────────────────

    def _is_terminated(self):
        if self.data.qpos[2] < MIN_HEIGHT:
            return True
        gravity_vec = quat_to_gravity_vector(self.data.qpos[BASE_QUAT_SLICE])
        if gravity_vec[2] > 0.5:   # tilted past ~60°
            return True
        return False

    # ── Domain randomization ──────────────────────────────────────────────────

    def _apply_domain_randomization(self):
        rng = self.np_random
        for i in range(self.model.njnt - 1):
            self.model.dof_damping[i + 6] *= rng.uniform(0.8, 1.2)
        self.model.body_mass[1]       *= rng.uniform(0.9, 1.1)
        self.model.geom_friction[0, 0] *= rng.uniform(0.7, 1.3)

    # ── Rendering ─────────────────────────────────────────────────────────────

    def render(self):
        if self.render_mode == "human" and self._renderer:
            self._renderer.update_scene(self.data)
            return self._renderer.render()

    def close(self):
        if self._renderer:
            self._renderer.close()