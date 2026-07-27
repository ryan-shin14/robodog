"""
robodog_env.py
==============
Round 14 — adds missing rewards from modern quadruped RL literature
(ANYmal, Mini Cheetah, Go1/Go2 papers) and re-tunes existing weights.

NEW REWARD TERMS (Round 14):
  foot_clearance   — reward swing feet for lifting off the ground.
                     Without this, feet drag instead of stepping.
  foot_slip        — penalize feet moving horizontally while in contact.
                     Prevents "skating" gait, critical for sim-to-real.
  orientation      — penalize body roll and pitch directly (not just
                     extreme tilt termination). Keeps torso level like Spot.
  joint_limit      — penalize joints approaching the hard limit.
                     Prevents weird extreme postures and self-collision.

EXISTING REWARD CHANGES (Round 14):
  heading_align gating kept but forward_vel now has a small ungated
  component (0.3 * r_forward) so the policy still gets SOME gradient
  even while learning to face the right direction. The gated portion
  (0.7 * r_forward * heading_align) still dominates. At yaw=90deg the
  heading penalty (weight 3.0, magnitude up to 1.0 there) still outweighs
  the max floor bonus (0.3*6.0=1.8 -> wait, checked: RW["forward_vel"]=6.0,
  so floor contributes up to 0.3*6.0*r_forward=1.8, heading penalty
  contributes -3.0*1.0=-3.0 at yaw=90 -- heading still dominates, so this
  shouldn't reopen the earlier 90deg-turn exploit, but watch yaw_deg on
  the first eval run to confirm.

  reference_tracking switched back to mean squared error (not per-leg
  max) early in training — the per-leg max (Round 12) is too harsh when
  no leg is tracking well yet. Re-introduced as a blend: mean + 0.5*max,
  so one bad leg still gets penalized without zeroing out the whole term.

FIXES applied when this was adopted as the working reference:
  - JOINT_LIMIT_RAD was 0.785 (45deg) but the XML's actual joint <range>
    is -60 to 60 (1.047 rad) -- confirmed repeatedly earlier in this
    project. Harmless today only because ACTION_SCALE=0.50 already keeps
    commands under even the wrong soft limit, but would silently start
    over-constraining the robot the next time ACTION_SCALE gets raised.
    Corrected to 1.047.
  - FOOT_CLEARANCE_TARGET's comment claimed "~4cm" but the value is 0.02
    (2cm) -- comment corrected to match the actual value.
  - Removed self._default_joint_pos (dead code -- reset() uses RSI
    exclusively now, nothing reads this anymore).

Robot structure:
  - 1 free-floating base (7 qpos: xyz + quaternion, 6 qvel: lin + ang vel)
  - 4 hips  (hip1-hip4),  hinge joints, range [-60, 60] deg
  - 4 knees (knee1-knee4), hinge joints, range [-60, 60] deg
  - 8 position actuators (kp=10, kv=1)
  - 4 foot touch sensors (foot1-foot4)
  - 1 IMU (gyro + accelerometer)

Foot layout (+x = forward, +y = left):
  foot1 = front-right, foot2 = front-left
  foot3 = rear-right,  foot4 = rear-left
  Trot diagonal pairs: (foot1,foot4) and (foot2,foot3)

Observation space (34 dims):
  [0:3]   base linear velocity
  [3:6]   base angular velocity
  [6:9]   projected gravity vector
  [9:17]  joint positions
  [17:25] joint velocities
  [25:29] foot contact flags
  [29]    target forward velocity
  [30:32] sin/cos(gait_phase)
  [32:34] cos/sin(yaw)  <- heading

Action space (8 dims): normalized [-1,1], scaled by ACTION_SCALE.
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

try:
    import torch  # noqa: F401
except ImportError:
    pass

import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces
from collections import deque


# ─── Constants ────────────────────────────────────────────────────────────────

ACTION_SCALE = 0.50      # radians
TARGET_VX    = 0.3       # m/s
MAX_STEPS    = 1000
MIN_HEIGHT   = 0.15      # meters

BASE_POS_SLICE    = slice(0, 3)
BASE_QUAT_SLICE   = slice(3, 7)
JOINT_POS_SLICE   = slice(7, 15)
BASE_LINVEL_SLICE = slice(0, 3)
BASE_ANGVEL_SLICE = slice(3, 6)
JOINT_VEL_SLICE   = slice(6, 14)

FOOT_SENSOR_INDICES = [4, 9, 14, 19]  # touch sensor per foot: foot1,2,3,4

DIAG_PAIR_A = (0, 3)   # foot1 (front-right) + foot4 (rear-left)
DIAG_PAIR_B = (1, 2)   # foot2 (front-left)  + foot3 (rear-right)

# Joint limits — used by joint_limit penalty.
# FIX: your XML's <joint range="-60 60"> is +/-1.047 rad, NOT +/-45deg
# (0.785 rad) -- confirmed against robodog.xml repeatedly earlier in this
# project. We penalize soft at 80% of the REAL limit so there's still
# room to maneuver.
JOINT_LIMIT_RAD  = 1.047   # hard limit (60deg) -- was incorrectly 0.785
JOINT_SOFT_RATIO = 0.80    # start penalizing at 80% = ~0.838 rad

# ─── Gait Clock ───────────────────────────────────────────────────────────────

TROT_CYCLE_STEPS = 50    # env steps/cycle = 50*4*0.003 = 0.60s ≈ 1.67Hz
                          # slightly faster than Round 13's 60 — Spot trots
                          # at ~1.5-2Hz at 0.3m/s, this is in that range
HIP_SWING  = 0.20
HIP_STANCE = -0.30
KNEE_STANCE = -0.15      # rad — slight bend during stance
KNEE_SWING  = -0.45      # rad — more bent during swing (foot clearance)

PHASE_OFFSET_A = 0.0
PHASE_OFFSET_B = np.pi

# Reward calibration: 0.15 rad RMSE → r_reference ~0.37
REF_SCALE_SQ = 0.15 ** 2

# ─── Foot clearance ───────────────────────────────────────────────────────────
# We need the z-position of each foot to compute clearance. In your XML the
# foot geometry is attached to body "foot1".."foot4". We look these up by
# name at init time rather than hardcoding indices.
FOOT_BODY_NAMES = ["foot1", "foot2", "foot3", "foot4"]

# Target foot lift height during swing (meters above floor).
# FIX: comment previously claimed "~4cm" -- the value below is 0.02 (2cm),
# a deliberately modest target appropriate for this robot's small leg
# length (~0.31m max reach) rather than a direct Spot-scale (~3-5cm) copy.
FOOT_CLEARANCE_TARGET = 0.02      # ideal lift = 2 cm
FOOT_CLEARANCE_SIGMA  = 0.015     # tolerance ≈ 1.5 cm

# ─── Reward weights ───────────────────────────────────────────────────────────
RW = {
    # Translation rewards (gated by heading_align)
    "forward_vel":        6.0,
    "net_displacement":   3.0,

    # Heading / lateral control
    # NOTE: lateral_vel=3.0 is ABOVE the 2.0 value that earlier rounds in
    # this project documented as collapsing mean_abs_action to ~0.028 (the
    # robot barely moving at all). Much has changed since then (heading
    # gating, different weights) so this may be fine, but watch
    # mean_abs_action in your first eval run to confirm it isn't a repeat.
    "lateral_vel":        3.0,
    "yaw_rate":           2.0,
    "heading":            3.0,

    # Posture
    "height":             2.0,
    "orientation":        2.0,    # NEW — penalize roll/pitch, keeps torso level

    # Smoothness / energy
    "action_mag":         0.05,
    "action_rate":        1.0,
    "joint_limit":        0.5,    # NEW — penalize near-limit joint angles

    # Gait quality
    "alive":              0.5,
    "gait_symmetry":      0.3,
    "reference_tracking": 1.5,
    "foot_clearance":     1.5,    # NEW — reward swing feet for lifting
    "foot_slip":          1.0,    # NEW — penalize feet sliding while planted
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
    w, x, y, z = quat
    siny_cosp = 2.0 * (w*z + x*y)
    cosy_cosp = 1.0 - 2.0 * (y*y + z*z)
    return np.arctan2(siny_cosp, cosy_cosp)


def body_frame_velocity(vx_world, vy_world, yaw):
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

        self.render_mode        = render_mode
        self.target_vx          = target_vx
        self.enable_domain_rand = enable_domain_rand

        # Look up foot site IDs for clearance computation.
        # mj_name2id returns -1 if not found — we warn rather than crash
        # so training still proceeds if site names differ from expected.
        self._foot_site_ids = []
        for name in FOOT_BODY_NAMES:
            sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, name)
            if sid == -1:
                print(f"WARNING: foot site '{name}' not found in XML.")
            self._foot_site_ids.append(sid)
        self._clearance_available = all(s >= 0 for s in self._foot_site_ids)

        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(8,), dtype=np.float32
        )
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(34,), dtype=np.float32
        )

        self._step_count  = 0
        self._last_action = np.zeros(8, dtype=np.float32)
        self._start_x     = 0.0
        self._phase       = 0.0
        self._x_history   = deque(maxlen=DISPLACEMENT_WINDOW)

        # Track previous foot positions for slip penalty (xy per foot)
        self._last_foot_xy = np.zeros((4, 2), dtype=np.float64)

        self._renderer = None
        if render_mode == "human":
            self._renderer = mujoco.Renderer(self.model)

        # NOTE: the old static "_default_joint_pos" crouch has been removed
        # (dead code) -- reset() below uses RSI exclusively, posing the
        # robot to match whatever gait phase gets randomly picked each
        # episode, so nothing reads a fixed default pose anymore.

    # ── RSI helpers ───────────────────────────────────────────────────────────

    def _ref_joints_at_phase(self, phase):
        """Reference joint positions at a given gait phase (for RSI)."""
        t_a = 0.5 * (1.0 + np.sin(phase + PHASE_OFFSET_A))
        t_b = 0.5 * (1.0 + np.sin(phase + PHASE_OFFSET_B))
        hip_a  = HIP_STANCE  + (HIP_SWING  - HIP_STANCE)  * t_a
        knee_a = KNEE_STANCE + (KNEE_SWING - KNEE_STANCE) * t_a
        hip_b  = HIP_STANCE  + (HIP_SWING  - HIP_STANCE)  * t_b
        knee_b = KNEE_STANCE + (KNEE_SWING - KNEE_STANCE) * t_b
        return np.array([hip_a, knee_a, hip_b, knee_b,
                         hip_b, knee_b, hip_a, knee_a], dtype=np.float32)

    def _ref_joint_vels_at_phase(self, phase):
        """Reference joint velocities at a given gait phase (for RSI)."""
        eff_dt   = 4 * self.model.opt.timestep
        dphi_dt  = 2 * np.pi / (TROT_CYCLE_STEPS * eff_dt)
        dta = 0.5 * np.cos(phase + PHASE_OFFSET_A) * dphi_dt
        dtb = 0.5 * np.cos(phase + PHASE_OFFSET_B) * dphi_dt
        return np.array([
            (HIP_SWING - HIP_STANCE)*dta,  (KNEE_SWING - KNEE_STANCE)*dta,
            (HIP_SWING - HIP_STANCE)*dtb,  (KNEE_SWING - KNEE_STANCE)*dtb,
            (HIP_SWING - HIP_STANCE)*dtb,  (KNEE_SWING - KNEE_STANCE)*dtb,
            (HIP_SWING - HIP_STANCE)*dta,  (KNEE_SWING - KNEE_STANCE)*dta,
        ], dtype=np.float32)

    def _get_foot_xy(self):
        """Return xy world-frame position of each foot site (4x2)."""
        xy = np.zeros((4, 2), dtype=np.float64)
        for i, sid in enumerate(self._foot_site_ids):
            if sid >= 0:
                xy[i] = self.data.site_xpos[sid, :2]
        return xy

    # ── Reset ─────────────────────────────────────────────────────────────────

    def reset(self, seed=None, options=None):
        """
        Reference State Initialization (RSI): pick a random trot phase,
        initialize joints to the matching reference pose and velocity.
        This biases exploration toward the gait template from step 1.
        """
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)

        phase    = self.np_random.uniform(0.0, 2 * np.pi)
        ref_pos  = self._ref_joints_at_phase(phase)
        ref_vel  = self._ref_joint_vels_at_phase(phase)

        self.data.qpos[BASE_POS_SLICE]  = [0.0, 0.0, 0.35]
        self.data.qpos[BASE_QUAT_SLICE] = [1.0, 0.0, 0.0, 0.0]
        self.data.qpos[JOINT_POS_SLICE] = ref_pos + self.np_random.uniform(-0.03, 0.03, 8)
        self.data.qvel[JOINT_VEL_SLICE] = ref_vel + self.np_random.uniform(-0.1,  0.1,  8)
        self.data.qpos[BASE_POS_SLICE] += self.np_random.uniform(-0.02, 0.02, 3)

        if self.enable_domain_rand:
            self._apply_domain_randomization()

        mujoco.mj_forward(self.model, self.data)

        self._step_count  = 0
        self._last_action = ref_pos / ACTION_SCALE
        self._start_x     = float(self.data.qpos[0])
        self._phase       = phase
        self._last_foot_xy = self._get_foot_xy()

        self._x_history.clear()
        self._x_history.append(self._start_x)

        return self._get_obs(), {}

    # ── Step ──────────────────────────────────────────────────────────────────

    def step(self, action):
        action = np.clip(action, -1.0, 1.0).astype(np.float32)
        self.data.ctrl[:] = action * ACTION_SCALE

        # Save foot positions BEFORE stepping (for slip penalty)
        prev_foot_xy   = self._last_foot_xy.copy()
        prev_contacts  = np.array([
            self.data.sensordata[i] > 0.1 for i in FOOT_SENSOR_INDICES
        ])

        for _ in range(4):
            mujoco.mj_step(self.model, self.data)
        self._step_count += 1

        self._phase = (self._phase + 2 * np.pi / TROT_CYCLE_STEPS) % (2 * np.pi)
        self._x_history.append(float(self.data.qpos[0]))

        curr_foot_xy  = self._get_foot_xy()
        self._last_foot_xy = curr_foot_xy

        reward     = self._compute_reward(action, prev_contacts, prev_foot_xy, curr_foot_xy)
        terminated = self._is_terminated()
        truncated  = self._step_count >= MAX_STEPS
        obs        = self._get_obs()

        self._last_action = action.copy()

        yaw = quat_to_yaw(self.data.qpos[BASE_QUAT_SLICE])
        body_fwd, body_lat = body_frame_velocity(
            self.data.qvel[0], self.data.qvel[1], yaw
        )
        gravity_vec = quat_to_gravity_vector(self.data.qpos[BASE_QUAT_SLICE])
        info = {
            "base_height":            float(self.data.qpos[2]),
            "forward_vel":            float(self.data.qvel[0]),
            "net_displacement_x":     float(self.data.qpos[0] - self._start_x),
            "yaw_deg":                float(np.degrees(yaw)),
            "body_frame_forward_vel": float(body_fwd),
            "body_frame_lateral_vel": float(body_lat),
            "pitch_proxy":            float(gravity_vec[0]),
            "roll_proxy":             float(gravity_vec[1]),
            "step":                   self._step_count,
        }

        return obs, reward, terminated, truncated, info

    # ── Observation ───────────────────────────────────────────────────────────

    def _get_obs(self):
        base_linvel   = self.data.qvel[BASE_LINVEL_SLICE].copy()
        base_angvel   = self.data.qvel[BASE_ANGVEL_SLICE].copy()
        gravity_vec   = quat_to_gravity_vector(self.data.qpos[BASE_QUAT_SLICE])
        joint_pos     = self.data.qpos[JOINT_POS_SLICE].copy()
        joint_vel     = self.data.qvel[JOINT_VEL_SLICE].copy()
        foot_contacts = np.array([
            float(self.data.sensordata[i] > 0.1)
            for i in FOOT_SENSOR_INDICES
        ], dtype=np.float32)
        target_vel    = np.array([self.target_vx], dtype=np.float32)
        gait_phase    = np.array([np.sin(self._phase), np.cos(self._phase)],
                                 dtype=np.float32)
        yaw           = quat_to_yaw(self.data.qpos[BASE_QUAT_SLICE])
        heading_obs   = np.array([np.cos(yaw), np.sin(yaw)], dtype=np.float32)

        obs = np.concatenate([
            base_linvel,    # 3   [0:3]
            base_angvel,    # 3   [3:6]
            gravity_vec,    # 3   [6:9]
            joint_pos,      # 8   [9:17]
            joint_vel,      # 8   [17:25]
            foot_contacts,  # 4   [25:29]
            target_vel,     # 1   [29]
            gait_phase,     # 2   [30:32]
            heading_obs,    # 2   [32:34]
        ]).astype(np.float32)

        assert obs.shape == (34,), f"Obs shape mismatch: {obs.shape}"
        return obs

    # ── Reward ────────────────────────────────────────────────────────────────

    def _compute_reward(self, action, prev_contacts, prev_foot_xy, curr_foot_xy):
        vx     = self.data.qvel[0]
        vy     = self.data.qvel[1]
        wz     = self.data.qvel[5]
        height = self.data.qpos[2]
        yaw    = quat_to_yaw(self.data.qpos[BASE_QUAT_SLICE])
        gvec   = quat_to_gravity_vector(self.data.qpos[BASE_QUAT_SLICE])

        # heading_align gates the two dominant translation rewards.
        # Clamped to [0,1]: cos(yaw)=1 facing forward, 0 at 90°, negative
        # capped to 0 (facing backward earns nothing, not negative forward).
        # Small ungated component (0.3) keeps gradient signal alive early
        # in training while the policy is still learning to face forward.
        heading_align = max(0.0, np.cos(yaw))

        # ── 1. Forward velocity ──────────────────────────────────────────────
        r_forward = np.exp(-4.0 * (vx - self.target_vx) ** 2)

        # ── 2. Net displacement ──────────────────────────────────────────────
        if len(self._x_history) >= DISPLACEMENT_WINDOW:
            actual   = self._x_history[-1] - self._x_history[0]
            expected = self.target_vx * (4 * self.model.opt.timestep) * DISPLACEMENT_WINDOW
            disp_err = (actual - expected) / (abs(expected) + 1e-6)
            r_net_displacement = np.exp(-8.0 * disp_err ** 2)
        else:
            r_net_displacement = 0.0

        # ── 3. Lateral drift ─────────────────────────────────────────────────
        r_lateral = -abs(vy)

        # ── 4. Yaw rate ──────────────────────────────────────────────────────
        r_yaw = -abs(wz)

        # ── 5. Heading penalty ───────────────────────────────────────────────
        # (1 - cos(yaw)): 0 at yaw=0, 1 at 90°, 2 at 180°. Smooth, bounded.
        r_heading = -(1.0 - np.cos(yaw))

        # ── 6. Height ────────────────────────────────────────────────────────
        r_height = -abs(height - 0.32)

        # ── 7. Orientation (NEW) ─────────────────────────────────────────────
        # Penalize body roll (gy) and pitch (gx) independently.
        # gvec = [gx, gy, gz]; gx≈0,gy≈0 when level. Both are in [-1,1].
        # This is what keeps the torso level during a real trot — without it
        # the policy may learn to lean heavily into turns or bob up/down.
        r_orientation = -(gvec[0] ** 2 + gvec[1] ** 2)

        # ── 8. Action magnitude ──────────────────────────────────────────────
        r_action = -np.sum(np.square(action))

        # ── 9. Action rate ───────────────────────────────────────────────────
        r_smooth = -np.sum(np.square(action - self._last_action))

        # ── 10. Joint limit (NEW) ────────────────────────────────────────────
        # Penalize joints that venture past JOINT_SOFT_RATIO of their hard
        # limit. The penalty grows quadratically beyond the soft threshold,
        # so brushing the soft limit costs little but hitting the hard limit
        # costs a lot. This naturally keeps postures away from extremes.
        joint_pos    = self.data.qpos[JOINT_POS_SLICE]
        soft_limit   = JOINT_LIMIT_RAD * JOINT_SOFT_RATIO
        excess       = np.maximum(0.0, np.abs(joint_pos) - soft_limit)
        r_joint_limit = -np.sum(excess ** 2)

        # ── 11. Alive bonus ──────────────────────────────────────────────────
        r_alive = 1.0 if abs(vx) > MIN_VX_FOR_ALIVE_BONUS else 0.0

        # ── 12. Gait symmetry ────────────────────────────────────────────────
        foot_contacts = np.array([
            self.data.sensordata[i] > 0.1 for i in FOOT_SENSOR_INDICES
        ])
        pair_a_down = bool(foot_contacts[DIAG_PAIR_A[0]]) and bool(foot_contacts[DIAG_PAIR_A[1]])
        pair_a_up   = not foot_contacts[DIAG_PAIR_A[0]] and not foot_contacts[DIAG_PAIR_A[1]]
        pair_b_down = bool(foot_contacts[DIAG_PAIR_B[0]]) and bool(foot_contacts[DIAG_PAIR_B[1]])
        pair_b_up   = not foot_contacts[DIAG_PAIR_B[0]] and not foot_contacts[DIAG_PAIR_B[1]]
        pairs_alternating = (pair_a_down and pair_b_up) or (pair_a_up and pair_b_down)
        r_gait = 1.0 if (
            (pair_a_down or pair_a_up) and
            (pair_b_down or pair_b_up) and
            pairs_alternating
        ) else 0.0

        # ── 13. Reference tracking ───────────────────────────────────────────
        phase_a = self._phase + PHASE_OFFSET_A
        phase_b = self._phase + PHASE_OFFSET_B
        t_a = 0.5 * (1.0 + np.sin(phase_a))
        t_b = 0.5 * (1.0 + np.sin(phase_b))

        ref_joints = np.array([
            HIP_STANCE  + (HIP_SWING  - HIP_STANCE)  * t_a,   # hip1
            KNEE_STANCE + (KNEE_SWING - KNEE_STANCE) * t_a,   # knee1
            HIP_STANCE  + (HIP_SWING  - HIP_STANCE)  * t_b,   # hip2
            KNEE_STANCE + (KNEE_SWING - KNEE_STANCE) * t_b,   # knee2
            HIP_STANCE  + (HIP_SWING  - HIP_STANCE)  * t_b,   # hip3
            KNEE_STANCE + (KNEE_SWING - KNEE_STANCE) * t_b,   # knee3
            HIP_STANCE  + (HIP_SWING  - HIP_STANCE)  * t_a,   # hip4
            KNEE_STANCE + (KNEE_SWING - KNEE_STANCE) * t_a,   # knee4
        ])

        per_joint_sq = np.square(joint_pos - ref_joints)
        leg_errors   = np.array([
            np.mean(per_joint_sq[0:2]),
            np.mean(per_joint_sq[2:4]),
            np.mean(per_joint_sq[4:6]),
            np.mean(per_joint_sq[6:8]),
        ])
        # Blend of mean and max: mean is learnable early, max prevents
        # one bad leg from hiding behind three good ones later.
        blended_error = 0.5 * np.mean(leg_errors) + 0.5 * np.max(leg_errors)
        r_reference_raw = np.exp(-blended_error / REF_SCALE_SQ)
        r_reference = r_reference_raw * (0.5 + 0.5 * r_forward)

        # ── 14. Foot clearance ─────────────────────────────────────────
        # Reward swing feet for reaching an appropriate swing height.
        # The reward peaks at FOOT_CLEARANCE_TARGET and falls off smoothly
        # if the foot is too low (dragging) or unnecessarily high.

        r_clearance = 0.0
        num_swing_feet = 0

        if self._clearance_available:
            for i, sid in enumerate(self._foot_site_ids):

                # Only reward feet that are currently in swing
                if not foot_contacts[i]:
                    foot_z = float(self.data.site_xpos[sid, 2])

                    # Gaussian reward centered at the desired clearance
                    clearance_error = foot_z - FOOT_CLEARANCE_TARGET
                    r_clearance += np.exp(
                        -(clearance_error ** 2) /
                        (2.0 * FOOT_CLEARANCE_SIGMA ** 2)
                    )

                    num_swing_feet += 1

            # Normalize so reward stays in [0,1] regardless of
            # how many feet happen to be in swing.
            if num_swing_feet > 0:
                r_clearance /= num_swing_feet

        # ── 15. Foot slip (NEW) ──────────────────────────────────────────────
        # Penalize feet that were in contact last step AND moved horizontally.
        # Skating gaits exploit the frictionless-looking nature of position
        # control — the actuator commands a position, MuJoCo tries to reach
        # it, and in so doing can slide the planted foot across the floor.
        # This is bad for sim-to-real: real feet have friction and can't slide.
        #
        # Penalty = sum of squared XY displacement for stance feet.
        # Only applies to feet that were ALREADY in contact (prev_contacts),
        # not to feet that just landed this step.
        r_slip = 0.0
        foot_delta_xy = curr_foot_xy - prev_foot_xy   # (4, 2)
        for i in range(4):
            if prev_contacts[i]:   # was in contact last step
                slip_sq = float(np.sum(foot_delta_xy[i] ** 2))
                r_slip -= slip_sq

        # ── Weighted sum ─────────────────────────────────────────────────────
        reward = (
            # Translation — gated + small ungated component
            RW["forward_vel"]       * (0.7 * r_forward * heading_align + 0.3 * r_forward)
          + RW["net_displacement"]  * r_net_displacement * heading_align

            # Heading / lateral
          - RW["lateral_vel"]       * abs(r_lateral)
          - RW["yaw_rate"]          * abs(r_yaw)
          - RW["heading"]           * abs(r_heading)

            # Posture
          - RW["height"]            * abs(r_height)
          - RW["orientation"]       * abs(r_orientation)

            # Smoothness / energy
          - RW["action_mag"]        * abs(r_action)
          - RW["action_rate"]       * abs(r_smooth)
          - RW["joint_limit"]       * abs(r_joint_limit)

            # Gait quality
          + RW["alive"]             * r_alive
          + RW["gait_symmetry"]     * r_gait
          + RW["reference_tracking"]* r_reference
          + RW["foot_clearance"]    * r_clearance
          - RW["foot_slip"]         * abs(r_slip)
        )

        return float(reward)

    # ── Termination ───────────────────────────────────────────────────────────

    def _is_terminated(self):
        if self.data.qpos[2] < MIN_HEIGHT:
            return True
        gvec = quat_to_gravity_vector(self.data.qpos[BASE_QUAT_SLICE])
        if gvec[2] > 0.5:   # tilted past ~60°
            return True
        return False

    # ── Domain randomization ──────────────────────────────────────────────────

    def _apply_domain_randomization(self):
        rng = self.np_random
        for i in range(self.model.njnt - 1):
            self.model.dof_damping[i + 6] *= rng.uniform(0.8, 1.2)
        self.model.body_mass[1]        *= rng.uniform(0.9, 1.1)
        self.model.geom_friction[0, 0] *= rng.uniform(0.7, 1.3)

    # ── Rendering ─────────────────────────────────────────────────────────────

    def render(self):
        if self.render_mode == "human" and self._renderer:
            self._renderer.update_scene(self.data)
            return self._renderer.render()

    def close(self):
        if self._renderer:
            self._renderer.close()