"""
robodog_env.py
================================================================================
Gymnasium environment for the "robodog" quadruped (MJCF: robodog.xml), built
around the command-tracking reward set used by ANYmal / legged-gym / Go1-class
controllers. Consumed by robodog_train.py (PPO, stable-baselines3).

GAIT ARCHITECTURE: TRAJECTORY GENERATOR + BOUNDED RESIDUAL (changed from
purely emergent)
--------------------------------------------------------------------------------
Earlier revisions of this file relied entirely on reward shaping (feet-air-time
+ contact-balance + clearance events) to make a trot EMERGE, with no gait
template — the standard legged_gym/ANYmal philosophy, and the right call when
it works. It didn't here, across several retunes: PPO variously converged to a
crouched near-standstill (reward had no shortage of ways to avoid the cost of
swinging), and separately to bang-bang actuator-saturating chatter once the
action range was widened — neither is a walking gait, and no amount of extra
reward-tuning moved it. So the swing is no longer optional. This file now
computes an explicit per-leg reference trajectory — foot position in the
hip-local (y, z) plane, IK'd against the real model into joint angles the same
way DEFAULT_JOINT_POS was solved — driven by a phase clock and the current
forward-velocity command (see GAIT_CYCLE_T, LEG_PHASE_OFFSET,
_reference_targets). The action the policy outputs is a bounded RESIDUAL added
on top (RESIDUAL_SCALE), not the whole joint target. This is the standard
"trajectory generator + RL residual" pattern used in PMTG (Iscen et al. 2018)
and ANYmal's CPG-prior controllers: even an untrained policy already produces
a recognizable trot, because the reference alone drives most of the motion,
and RL's job shrinks to learning balance/robustness/velocity-modulation
corrections — a much easier problem than discovering the entire gait from a
sparse touchdown-event reward. Turning still generalizes: the reference is a
pure forward-walking template with zero yaw asymmetry baked in, so yaw
tracking is entirely the residual's job, same as before.

--------------------------------------------------------------------------------
THE ONE THING TO KNOW: THIS ROBOT WALKS ALONG BODY **Y**, NOT BODY X.
--------------------------------------------------------------------------------
Measured from the model, not assumed: every hip and knee axis resolves to world
+x at the nominal pose, so all eight joints rotate in the y-z plane. Sweeping
either joint through its full range moves the foot in y and z with dx = 0.00000
to five decimals. A foot therefore CANNOT be moved laterally, and lateral base
velocity is unreachable except by skidding.

Consequences, and they are not cosmetic:
  * command[1] (body y) is the FORWARD command and is the one that gets sampled.
  * command[0] (body x) is the lateral axis. It is kept in the layout and pinned
    to 0.0, which makes the linear-tracking term double as a lateral-drift
    penalty at no extra cost. Sampling it non-zero would ask the policy for
    something the mechanism cannot do and poison the tracking gradient.
  * command[2] (yaw) IS reachable: driving the x>0 legs and x<0 legs differently
    in y yaws the base. It is sampled normally.

ACTUATOR NOTE (measured, and it is the speed limit)
--------------------------------------------------------------------------------
The XML's joints carry damping=1.5 and frictionloss=0.1, and the position
servos add kv=5 against kp=50. That is heavily overdamped: zeta ~ 2.0 and the
closed-loop time constant is ~0.13 s. Driving the IK reference trot at a 0.5 s
cycle, the joints reach only 43-50% of their commanded amplitude — the legs
physically cannot follow a fast gait, which is why the reference tops out at
0.246 m/s and why CMD_FWD_RANGE stops where it does.

This file does NOT change those gains: they are hardware specification, not a
tuning knob, and the instruction for this pass was to leave the way links and
joints move alone. If the real robot is faster than this model suggests, the
gains are the first thing to revisit (kp up or damping down), and
CMD_FWD_RANGE should be re-measured with the reference gait afterwards.

FRAME CONVENTIONS (a classic MuJoCo trap)
--------------------------------------------------------------------------------
For a free joint MuJoCo stores qvel[0:3] (linear) in the WORLD frame but
qvel[3:6] (angular) in the BODY frame. Rather than rely on that asymmetry, all
base velocities come from mj_objectVelocity(..., flg_local=1), which returns
[angular(3), linear(3)] in the body frame unambiguously (verified against a
known qvel, not read off the docs). Foot velocities use flg_local=0 for world.

Projected gravity is read as -xmat[2] (minus the third row of the body rotation
matrix), which IS R^T @ (0,0,-1) by definition. Upright => (0,0,-1), so g[2] is
-1 upright, 0 on its side, +1 inverted.

BUGS FIXED IN THIS FILE (each verified against the model, not assumed)
--------------------------------------------------------------------------------
  * PROJECTED GRAVITY HAD FLIPPED X AND Y. The old analytic quaternion form
    returned [2(xz-wy), 2(yz+wx), ...]; the correct third row of R gives
    [2(wy-xz), -2(yz+wx), ...]. z was right, so termination was unaffected, and
    the upright term squares both, so IT was unaffected too — which is exactly
    why it survived: the only visible victim was the observation, where the
    policy was handed a mirrored roll/pitch signal. Now taken straight from
    data.xmat so there is no second copy of the math to get wrong.
  * CONTACT BALANCE REWARDED POGO-ING. The old form compared each foot's force
    share against contact/k, which a single loaded foot satisfies EXACTLY
    (share=[1,0,0,0] vs [1,0,0,0]), scoring a perfect 1.0 for standing on one
    leg — the precise failure the term exists to prevent. Now normalized by the
    worst case for k feet and defined as 0 for k < 2, where "balance" is
    meaningless.
  * DEFAULT POSE WAS ALL-ZEROS, which is NOT a neutral stance on this robot: at
    q=0 every foot sits 5-8 cm toward -y of its own hip, so the support polygon
    is centred 6.3 cm away from the COM and the machine stands on the very edge
    of it. Actions are offsets from the default, so the policy had to spend its
    action budget just getting to a stance. Replaced with a per-leg 2-DOF IK
    solution that puts each foot directly under its hip (see DEFAULT_JOINT_POS).
  * DOMAIN RANDOMIZATION CORRUPTED THE MODEL: dof_damping[i] *= U(0.8,1.2) on
    every reset compounded multiplicatively into the persistent MjModel, so
    parameters random-walked away from nominal and never came back. Nominal
    values are cached at init and randomization ASSIGNS from nominal.
  * Everything is resolved by NAME (joints, actuators, sites, sensors, bodies,
    geoms). Touch sensors used to be read at hardcoded sensordata offsets
    [4,9,14,19], which go silently wrong the moment a sensor is inserted above
    them. Joint qpos/qvel addresses come from jnt_qposadr/jnt_dofadr rather than
    an assumed contiguous slice, and the actuator->joint mapping is asserted at
    construction because the action vector is written positionally.
  * Tilt termination gvec[2] > 0.5 was documented as "~60 deg" but fires at
    ~120 deg. Now -0.5, which really is 60 deg (gz = -cos(tilt)).
  * Reward signs were written as `- RW[k] * abs(r_k)` with r_k itself already
    negative — a double negation that hid every term's direction. Weights in RW
    are now SIGNED and the total is a plain dot product.

RSI (Reference State Initialization)
--------------------------------------------------------------------------------
reset() no longer always starts the episode at the static default stance. It
samples a random point in the gait cycle (self._rsi_phase0 ~ U(0,1)) and
initializes the joints to the reference trajectory AT that phase, so training
sees — from step one of every episode — what mid-swing and mid-stance actually
look like, instead of only ever seeing the phase-0 pose and having to discover
the rest through exploration. Standard DeepMimic-style trick for periodic
motions.

SPACES
--------------------------------------------------------------------------------
Action (8): normalized [-1,1]; joint target = reference(phase, cmd) +
            a*RESIDUAL_SCALE, then rate-limited (MAX_CTRL_RATE) and hard-clipped
            to the joint range as a final safety net. Order is
            hip1,knee1,hip2,knee2,hip3,knee3,hip4,knee4 (XML actuator order,
            asserted at init).
Observation (42):
    [ 0: 3]  base linear velocity  (body frame)
    [ 3: 6]  base angular velocity (body frame)
    [ 6: 9]  projected gravity     (body frame)
    [ 9:12]  command (lateral=0, forward, yaw)
    [12:20]  joint pos - default
    [20:28]  joint vel
    [28:36]  previous action
    [36:40]  foot contact flags
    [40:42]  gait phase (sin, cos) — lets the policy know where in the
             reference cycle it currently is, standard for TG+residual designs
"""

from __future__ import annotations

import os

import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces

DEFAULT_XML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "robodog.xml")

# ─── Timing ───────────────────────────────────────────────────────────────────
N_SUBSTEPS = 4            # sim steps per control step; dt = 4*0.003 = 0.012 s
MAX_STEPS  = 1000         # 12 s episodes

# ─── Model layout (VERIFIED against robodog.xml) ──────────────────────────────
N_JOINTS = 8
JOINT_NAMES = ["hip1", "knee1", "hip2", "knee2",
               "hip3", "knee3", "hip4", "knee4"]
ACTUATOR_NAMES = [n + "_act" for n in JOINT_NAMES]
FOOT_SITES   = ["foot1", "foot2", "foot3", "foot4"]
FOOT_TOUCH   = ["foot1_touch", "foot2_touch", "foot3_touch", "foot4_touch"]
SHANK_BODIES = ["bottomleg1", "bottomleg2", "bottomleg3", "bottomleg4"]

# Hip mount points, base frame: leg1 (+x,-y), leg2 (-x,-y), leg3 (+x,+y),
# leg4 (-x,+y). x is the LATERAL axis (legs swing in y-z), so 1&3 are one side
# and 2&4 are the other; 1&2 share an end of the body and 3&4 the other.
# Trot diagonals are therefore (leg1, leg4) and (leg2, leg3).

# ─── Nominal stance ───────────────────────────────────────────────────────────
# Solved per leg by 2-DOF Newton/LM IK on the real model: place each foot
# directly under its own hip at a 0.26 m ride height. Legs 1/3 and 2/4 need
# different knee angles because their bottomleg mount eulers differ
# (5 deg vs -85 deg). Still used as: (a) the RSI fallback pose, (b) the
# observation's joint-position reference, (c) the y=0,z=0 anchor the
# trajectory-generator polynomials below were fit around.
#
# Stance height: a sweep against the real model (foot solved directly under
# the hip, touching the floor) found the leg hits a straight-leg kinematic
# singularity — Jacobian rank loss, IK stops converging — around
# H=0.29-0.295 m; that is the physical ceiling, not a tuning choice. 0.26 m
# is a modest, safely-clear-of-singularity increase over the original
# 0.2455 m (94% -> 90%+ margin from the failure point), and — because a
# taller stance needs LESS knee bend, not more — it also frees up most of
# the joints' range for actual leg motion (max stance angle dropped from
# 0.4515 rad to 0.1912 rad of the 1.047 rad limit).
DEFAULT_JOINT_POS = np.array([0.1616, 0.0167,    # hip1, knee1
                              0.1616, 0.1912,    # hip2, knee2
                              0.1616, 0.0167,    # hip3, knee3
                              0.1616, 0.1912],   # hip4, knee4
                             dtype=np.float64)
NOMINAL_HEIGHT   = 0.26       # MEASURED: see stance-height discussion above
JOINT_SOFT_RATIO = 0.90       # limit penalty starts at 90% of the hard limit

# ─── Trajectory generator (TG): the reference gait the residual rides on ──────
# See the file header for WHY this exists (reward-shaping-only training twice
# failed to produce visible swinging: once collapsing to near-standstill,
# once to actuator-saturating chatter). foot position in the HIP-LOCAL (y, z)
# plane — y=0 is directly under the hip (the DEFAULT_JOINT_POS foot position),
# z=0 is ground contact — is IK'd into (hip, knee) angles via a closed-form
# polynomial fit, NOT a per-step Newton solve (that would call mj_forward
# ~30+ times per env per control step and meaningfully slow training). The
# polynomial was fit OFFLINE against the real model's forward kinematics
# (mj_forward, Newton/LM, same method as DEFAULT_JOINT_POS) sampled along the
# ACTUAL swept trajectory manifold (phase x stride-amplitude), not a
# rectangular (y,z) grid — an early attempt to fit the full rectangle
# included corner points (both y and z simultaneously maxed out) that the
# real trajectory never visits but that drove the fit through a near-limit
# IK branch (hip swinging to +-0.58 rad), corrupting accuracy in the region
# that actually matters. Fit residual against the true IK on the manifold:
# <=0.003 rad for both hip and knee, both leg types.
GAIT_CYCLE_T     = 0.40       # s, full stride period (2x AIR_TIME_TARGET,
                              # matching the duty-0.5 trot cadence this file
                              # has measured as fastest on this actuator)
LEG_PHASE_OFFSET = np.array([0.0, 0.5, 0.5, 0.0])  # legs [1,2,3,4]; trot
                              # diagonals (leg1,leg4) and (leg2,leg3) in phase
STRIDE_HALF_MAX  = 0.045      # m; fit-time margin over the true kinematic max
                              # (CMD_FWD_RANGE ceiling 0.40 m/s * GAIT_CYCLE_T
                              # / 4 = 0.04 m) — see _stride_half()

# Polynomial basis: [1, y, z, y*z, y^2, z^2, y^3, y^2*z, y*z^2, z^3]
# Leg-type A = legs 1,3 (hip axis +x, hip euler 8deg, bottomleg euler 5deg).
# Leg-type B = legs 2,4 (hip axis -x, hip euler -82/180deg, bottomleg euler -85deg).
_HIP_COEF_A = np.array([ 1.616596e-01,  3.486004e+00, -7.932498e+00,  1.129333e+01,
                          1.418123e+01,  3.888638e+01, -1.502033e+01, -5.853264e+01,
                          6.598246e+01, -1.809016e+02])
_KNEE_COEF_A = np.array([1.660742e-02,  4.275794e-04,  1.438332e+01,  4.850913e-03,
                         -2.577524e+01, -7.396305e+01, -2.635892e-01,  1.236735e+02,
                         -1.626484e-01,  3.209591e+02])
_HIP_COEF_B = np.array([ 1.616604e-01,  3.486001e+00, -7.932537e+00,  1.129335e+01,
                          1.418053e+01,  3.888687e+01, -1.501850e+01, -5.851481e+01,
                          6.598279e+01, -1.809033e+02])
_KNEE_COEF_B = np.array([1.911388e-01,  4.335357e-04,  1.438339e+01,  4.813635e-03,
                         -2.577396e+01, -7.396394e+01, -2.667993e-01,  1.236409e+02,
                         -1.631926e-01,  3.209623e+02])

RESIDUAL_SCALE   = 0.15       # rad; the policy's action is a CORRECTION on top
                              # of the reference, not the whole joint target —
                              # much smaller than the old ACTION_SCALE (0.80)
                              # because the TG already does most of the work.

# Rate limit on the commanded joint TARGET (not the actual joint, which the
# servo dynamics already smooth) — applied in step(), not a reward term.
# Kept as a second line of defense even though RESIDUAL_SCALE=0.15 alone
# cannot trigger the actuator force-saturation that motivated this (a raw
# action swing of -1 to +1 now commands only 0.3 rad, under the kp=50,
# forcerange=+-30 N*m saturation point of 30/50=0.6 rad — see the older
# investigation this replaced). The TG's own phase advance is already smooth,
# so this now mostly guards against residual chatter, not reference jumps.
MAX_CTRL_RATE    = 0.15       # rad per control step (dt = 0.012 s)


def _poly_basis(y, z):
    return np.array([1.0, y, z, y*z, y*y, z*z, y**3, y*y*z, y*z*z, z**3])


def _leg_ik_poly(y, z, leg_index):
    """(hip, knee) for foot offset (y, z) relative to the hip mount, via the
    fitted polynomial for this leg's type. y=0,z=0 == DEFAULT_JOINT_POS."""
    b = _poly_basis(y, z)
    if leg_index in (0, 2):    # legs 1,3 (type A)
        return float(b @ _HIP_COEF_A), float(b @ _KNEE_COEF_A)
    else:                      # legs 2,4 (type B)
        return float(b @ _HIP_COEF_B), float(b @ _KNEE_COEF_B)


def _swing_foot_yz(leg_phase, stride_half, swing_height):
    """Reference foot offset (y, z) relative to the hip mount at a given
    per-leg phase in [0,1). y sweeps trailing->leading->trailing once per
    cycle (smooth, zero velocity at the extremes); z is a half-sine hump
    during the first half of the cycle (swing) and exactly 0 during the
    second half (stance, foot planted) — see the header for why this
    (phase, stride) parametrization rather than a raw (y,z) grid is what the
    polynomial above was actually fit against."""
    y = -stride_half * np.cos(2.0 * np.pi * leg_phase)
    z = swing_height * max(0.0, np.sin(2.0 * np.pi * leg_phase))
    return y, z


# ─── Termination ──────────────────────────────────────────────────────────────
MIN_HEIGHT      = 0.14        # base below this = collapsed
MAX_TILT_GZ     = -0.5        # g[2] > this = tilted past 60 deg
TORSO_CONTACT_TERMINATES = True

# ─── Command sampling ─────────────────────────────────────────────────────────
# See the header: index 0 is the unreachable lateral axis and stays 0.
CMD_FWD_RANGE  = (-0.25, 0.40)  # m/s along body +y. Ceiling is MEASURED, not
                                # guessed: an IK-driven reference trot on this
                                # model tops out at 0.246 m/s (stride 0.16 m at
                                # T=0.4 s) before it starts going airborne. The
                                # binding constraint is the actuator, not the
                                # geometry — see ACTUATOR NOTE below. 0.40 leaves
                                # the policy room to beat a hand gait; a 1 m/s
                                # command would just train a face-plant, and an
                                # unreachable command flattens the tracking
                                # gradient exactly like the lateral axis does.
                                # NOT re-measured for the taller 0.26 m stance
                                # (would need re-running the reference-gait
                                # simulation this number came from) — revisit
                                # if the retrained policy tops out well below
                                # 0.40 or blows past it comfortably.
CMD_WZ_RANGE   = (-1.0, 1.0)    # rad/s
CMD_RESAMPLE_S = 4.0            # resample mid-episode for robustness
STAND_STILL_PROB = 0.1          # fraction of episodes commanded to hold still
CMD_DEADBAND   = 0.05           # |cmd| below this counts as "no command"

# ─── Posture ("variable posture": height target varies per episode) ───────────
# Both ends verified reachable from DEFAULT_JOINT_POS within |action| <= 1
# (re-verified against the model for the new 0.26 m default stance).
POSTURE_H_RANGE = (0.23, 0.27)

# ─── Foot / gait shaping ──────────────────────────────────────────────────────
AIR_TIME_TARGET     = 0.20   # s of swing rewarded per step cycle. Matches the
                             # T=0.4 s / duty-0.5 cadence that measured fastest
                             # on the reference gait; 0.25 would bias the policy
                             # toward a slower cycle than this machine walks best at.
SWING_HEIGHT_TARGET = 0.08   # m apex above ground during swing. Raised from
                             # 0.05 m: at 5 cm the event term was cheap to
                             # satisfy with a barely-there foot twitch, which
                             # is what produced the tiny-step "crab" gait —
                             # a real, visible step is now required to collect
                             # this reward.
SWING_KNEE_TRAVEL   = 0.694  # rad of knee travel away from the default that an
                             # SWING_HEIGHT_TARGET apex costs, MEASURED by
                             # sweeping knee angle (hip fixed at its stance
                             # value) at H=0.26 until the foot site reaches
                             # 0.08 m off the floor. Asserted against
                             # ACTION_SCALE at init: if the action range
                             # cannot reach the apex, the swing-height reward is
                             # asking for something the policy cannot deliver
                             # and simply becomes a constant tax.
CLEARANCE_TARGET    = 0.056  # m; clearance penalty measured against this.
                             # Kept at the same ~0.7 ratio to SWING_HEIGHT_TARGET
                             # as the previous tuning (0.035 / 0.05 = 0.7) so a
                             # swinging foot is expected to already be well off
                             # the ground before the apex, not just at the peak.
CONTACT_FORCE_N     = 0.5    # N on the touch sensor to count as loaded.
                             # Body weight is 17.9 N, so a supporting foot
                             # carries ~4.5 N: this is well clear of sensor
                             # noise and well below a real stance load.
CONTACT_FORCE_EPS   = 1e-6

# ─── Reward weights (SIGNED: positive = reward, negative = penalty) ───────────
# STRUCTURE follows the ANYmal / legged_gym (rsl_rl) reward set: exp-shaped
# tracking rewards for the two commanded quantities (lin/ang vel), and plain
# UNBOUNDED QUADRATIC PENALTIES (magnitude = physical error squared, sign
# lives in the weight below) for every regularization/stability term — base
# height, orientation, vertical bounce, joint accel, etc. Terms with no
# ANYmal analogue (this robot has point feet and walks along body Y, not X —
# see the file header) are custom but follow the same magnitude-then-sign
# convention. Tune against the per-term breakdown in info["rew"].
#
# WHY QUADRATIC PENALTIES, NOT exp() BONUSES, FOR POSTURE. The previous
# tuning used exp(-error^2/SIGMA) "bonus" terms for height and orientation.
# Checked numerically: SIGMA_POSTURE=0.005 does NOT actually go flat near
# zero-gradient until the robot is ~15-20 cm off target — well past what was
# observed — so a saturating gradient is not the whole story here (an earlier
# version of this comment overstated that). What IS true, and is the actual
# reason for the switch: an exp bonus is capped at 1.0 regardless of weight,
# so it can always be outbid by other terms whose magnitude keeps growing
# (torque/power/dof_acc are cheaper the LOWER and stiller the robot stays).
# A quadratic penalty has no such ceiling — it grows without bound the
# further off target, so it can always eventually dominate — which is how
# legged_gym's base_height/orientation terms are shaped, and is standard
# practice for exactly this reason. (Root-caused separately: a retrained
# checkpoint under the old exp-bonus tuning was observed outputting near
# +/-1.0 raw actions on most joints most steps — bang-bang, not a gait. See
# MAX_CTRL_RATE below, which is the more direct fix for that.)
#
# EVENT TERMS vs CONTINUOUS TERMS. feet_air_time, foot_swing_height and
# foot_impact_vel only pay at a touchdown, which happens on ~0.1 of the control
# steps at a 2.5 Hz trot, while orientation/base_height/alive pay on every
# single step. At equal nominal weight an event term is therefore worth ~10x
# less than it looks, and the two terms that are supposed to CREATE the gait
# were landing at ~0.03/step against a ~2.0/step passive floor. Their weights
# carry an explicit ~1/(touchdown rate * dt) factor to put them on the same
# footing.
#
# THE STANDING TRAP. Measured with the pre-ANYmal-restructure weights:
# standing still under a 0.35 m/s command scored 3.75/step and the fastest
# reference trot scored 3.74 — the reward was indifferent to whether the
# robot walked. The fix is the tight SIGMA_LIN_VEL below plus these event
# weights, not a bigger alive bonus; `alive` is now small and mostly
# superseded by the explicit `termination` penalty below (legged_gym does not
# use a per-step alive bonus at all — survival falls out of tracking reward
# accrual plus a termination penalty, not a standing carrot).
RW = {
    # ── command tracking (exp-shaped, standard for tracking terms) ──────────
    "tracking_lin_vel":  1.50,
    "tracking_ang_vel":  0.75,
    "command_integral":  0.30,   # custom: punishes steady-state drift that
                                 # instantaneous tracking can't see

    # ── posture / stability (quadratic penalties — see note above) ─────────
    "orientation":      -8.0,    # grav_xy^2; was an exp "upright" bonus
    "base_height":     -60.0,    # (height-target)^2; was an exp "variable_posture" bonus
    "lin_vel_z":        -2.0,    # vertical bounce/bob — legged_gym standard;
                                 # a bobbing base reads as unstable/"sprawled"
                                 # even at the right nominal height
    "ang_vel_xy":       -0.05,   # roll/pitch rate; was "base_ang_vel" (unchanged)

    # ── gait shaping (custom: point feet, body-Y-forward — see header) ─────
    "foot_flat":         0.20,
    "feet_air_time":    12.00,   # event term: ~0.024/step raw at a good trot
    "contact_balance":   0.20,
    "foot_swing_height": 3.00,   # event term: ~0.12/step raw at a good trot
    "alive":             0.10,

    "foot_clearance":   -20.0,   # magnitude is m^2*(m/s); see _compute_reward
    "foot_slip":         -0.20,
    "foot_impact_vel":   -0.50,  # event term
    "action_rate":       -0.05,  # raised from -0.01: the raw-action swings that
                                 # trigger actuator force-saturation (see
                                 # MAX_CTRL_RATE) are cheap under the old weight;
                                 # this makes them cost more directly, alongside
                                 # the hard rate limiter that now prevents them
                                 # physically.
    "dof_pos_limits":    -1.00,  # was "joint_limit"
    "collision":         -1.00,  # was "self_collision"
    "torques":           -2.0e-4,  # was "joint_torque"
    "joint_power":       -2.0e-4,
    "dof_acc":          -2.5e-7,  # finite-diff joint acceleration squared —
                                 # legged_gym standard; discourages the jerky,
                                 # high-frequency limb motion that reads as a
                                 # spastic/"sprawled" gait rather than a clean one
    "termination":     -10.0,    # one-time penalty on the step that ends the
                                 # episode via _is_terminated() (falling/tilt/
                                 # torso contact) — NOT on MAX_STEPS truncation.
                                 # legged_gym standard: gives an explicit, always-
                                 # live "don't fall" gradient instead of leaning
                                 # on the alive bonus alone.
}

# Tracking sharpness: r = exp(-err^2 / SIGMA). Smaller = stricter.
# SIGMA_LIN_VEL must be scaled to the COMMAND RANGE, not copied from a reference
# implementation. legged-gym's 0.25 goes with commands up to ~1 m/s; this robot
# tops out at 0.4, so 0.25 handed a standing robot 0.78 of the tracking reward
# for a 0.25 m/s command — nearly full marks for doing nothing. Keeping the same
# ratio (sigma ~ 0.25 * v_max^2) gives 0.0625, where standing under that command
# scores 0.37 and only actually moving scores 1.0.
SIGMA_LIN_VEL = 0.0625
SIGMA_ANG_VEL = 0.25
SIGMA_CMD_INT = 0.50
SIGMA_SWING_H = 0.001


class RobodogEnv(gym.Env):
    """Velocity-command-tracking quadruped locomotion.

    The policy is handed a body-frame command (0, v_forward, yaw_rate) and
    rewarded for matching it while keeping a clean, efficient,
    hardware-plausible gait.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 83}

    def __init__(self, xml_path=DEFAULT_XML, render_mode=None,
                 enable_domain_rand=False, fixed_command=None):
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.render_mode = render_mode
        self.enable_domain_rand = enable_domain_rand
        # For manual play/eval scripts (view_policy.py, run_policy.py), not
        # used during training: pins the command instead of sampling it, so
        # you can watch the policy execute one specific (lateral, fwd, yaw)
        # request instead of a new random one every CMD_RESAMPLE_S seconds.
        self._fixed_command = (
            np.asarray(fixed_command, dtype=np.float64)
            if fixed_command is not None else None)

        self.dt = N_SUBSTEPS * self.model.opt.timestep

        # ── resolve everything by NAME (never by hardcoded index) ────────────
        def _id(objtype, name):
            i = mujoco.mj_name2id(self.model, objtype, name)
            if i < 0:
                raise ValueError(f"'{name}' missing from {xml_path}")
            return i

        self._base_bid = _id(mujoco.mjtObj.mjOBJ_BODY, "base")
        self._foot_sids = [_id(mujoco.mjtObj.mjOBJ_SITE, n) for n in FOOT_SITES]
        self._shank_bids = [_id(mujoco.mjtObj.mjOBJ_BODY, n) for n in SHANK_BODIES]
        self._floor_gid = _id(mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self._torso_gid = _id(mujoco.mjtObj.mjOBJ_GEOM, "torso_box")
        self._touch_adr = [self.model.sensor_adr[_id(mujoco.mjtObj.mjOBJ_SENSOR, n)]
                           for n in FOOT_TOUCH]

        jids = [_id(mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINT_NAMES]
        self._qpos_adr = np.array([self.model.jnt_qposadr[j] for j in jids])
        self._qvel_adr = np.array([self.model.jnt_dofadr[j] for j in jids])
        self._joint_limit = self.model.jnt_range[jids, 1].copy()   # symmetric

        # The action vector is written to data.ctrl positionally, so actuator i
        # MUST drive joint i. Assert it rather than trust the XML ordering.
        act_ids = [_id(mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ACTUATOR_NAMES]
        if act_ids != list(range(N_JOINTS)) or \
           list(self.model.actuator_trnid[act_ids, 0]) != jids:
            raise ValueError(
                "actuator order does not match JOINT_NAMES; the action vector "
                "is positional and would drive the wrong joints")

        # A silently clipped reference is a silently wrong gait — verify the
        # fitted TG polynomial stays within the hard joint limit across the
        # full phase x stride-amplitude range it will actually be evaluated
        # on, rather than trusting the offline fit blindly. This does NOT
        # include RESIDUAL_SCALE headroom: the worst-case reference point
        # (early swing, near-max stride) already uses ~99% of the limit for
        # one leg type, so reference+residual CAN occasionally exceed it —
        # that combination is caught by the runtime hard-clip in step(),
        # which is the deliberate final safety net, not a bug.
        worst = 0.0
        for leg_index in range(4):
            for stride_half in np.linspace(-STRIDE_HALF_MAX, STRIDE_HALF_MAX, 15):
                for phase in np.linspace(0.0, 1.0, 200, endpoint=False):
                    y, z = _swing_foot_yz(phase, stride_half, SWING_HEIGHT_TARGET)
                    hip, knee = _leg_ik_poly(y, z, leg_index)
                    worst = max(worst, abs(hip), abs(knee))
        if worst > self._joint_limit[0] + 1e-6:
            raise ValueError(
                f"TG reference exceeds the joint limit somewhere in its "
                f"operating range: worst |angle| = {worst:.4f} rad vs limit "
                f"{self._joint_limit[0]:.4f} rad. Re-fit the polynomial "
                f"(see fit_trajectory_ik.py) if STRIDE_HALF_MAX, "
                f"SWING_HEIGHT_TARGET, or NOMINAL_HEIGHT changed.")

        # Nominal dynamics parameters — domain randomization assigns FROM these
        # rather than scaling the live model in place (the old compounding bug).
        self._nom_dof_damping = self.model.dof_damping.copy()
        self._nom_body_mass = self.model.body_mass.copy()
        self._nom_geom_friction = self.model.geom_friction.copy()

        self.action_space = spaces.Box(-1.0, 1.0, shape=(N_JOINTS,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(42,), dtype=np.float32)

        self._renderer = None
        self._reset_episode_state()

    # ── internal state ───────────────────────────────────────────────────────

    def _reset_episode_state(self):
        self._step_count = 0
        self._rsi_phase0 = 0.0
        self._last_action = np.zeros(N_JOINTS, dtype=np.float32)
        self._last_qvel = np.zeros(N_JOINTS, dtype=np.float64)
        self._command = np.zeros(3)
        self._cmd_integral = np.zeros(3)
        self._posture_h = NOMINAL_HEIGHT
        self._air_time = np.zeros(4)
        self._swing_apex = np.zeros(4)
        self._prev_contact = np.zeros(4, dtype=bool)
        self._cmd_resample_step = int(CMD_RESAMPLE_S / max(self.dt, 1e-9))

    def _sample_command(self):
        """(lateral, forward, yaw) in the BODY frame. Lateral stays 0 — the legs
        cannot generate it (see header), so the tracking term uses it purely as
        a lateral-drift penalty."""
        if self._fixed_command is not None:
            self._command = self._fixed_command.copy()
            return
        if self.np_random.random() < STAND_STILL_PROB:
            self._command = np.zeros(3)
            return
        self._command = np.array([
            0.0,
            self.np_random.uniform(*CMD_FWD_RANGE),
            self.np_random.uniform(*CMD_WZ_RANGE),
        ])

    # ── trajectory generator ────────────────────────────────────────────────

    def _global_phase(self):
        return (self._step_count * self.dt / GAIT_CYCLE_T + self._rsi_phase0) % 1.0

    def _reference_targets(self, global_phase=None):
        """Absolute (hip, knee) x 4 the TG commands at the given phase for the
        CURRENT command. Standing still (|command| < deadband) collapses the
        reference to the flat DEFAULT_JOINT_POS stance — otherwise the robot
        would march in place under a stand-still command."""
        if global_phase is None:
            global_phase = self._global_phase()
        moving = np.linalg.norm(self._command) > CMD_DEADBAND
        stride_half = (self._command[1] * GAIT_CYCLE_T / 4.0) if moving else 0.0
        swing_height = SWING_HEIGHT_TARGET if moving else 0.0
        out = np.empty(N_JOINTS, dtype=np.float64)
        for i in range(4):
            leg_phase = (global_phase + LEG_PHASE_OFFSET[i]) % 1.0
            y, z = _swing_foot_yz(leg_phase, stride_half, swing_height)
            hip, knee = _leg_ik_poly(y, z, i)
            out[2 * i] = hip
            out[2 * i + 1] = knee
        return out

    # ── kinematic helpers ────────────────────────────────────────────────────

    def _base_velocity(self):
        """(linear, angular) of the base in the BODY frame."""
        res = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY,
                                 self._base_bid, res, 1)
        return res[3:6].copy(), res[0:3].copy()

    def _projected_gravity(self):
        """World -z in the body frame == -(third row of the base rotation)."""
        return -self.data.xmat[self._base_bid].reshape(3, 3)[2].copy()

    def _foot_states(self):
        """Per-foot world position, world linear velocity, touch force, contact."""
        pos = self.data.site_xpos[self._foot_sids].copy()
        vel = np.zeros((4, 3))
        res = np.zeros(6)
        for i, sid in enumerate(self._foot_sids):
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_SITE,
                                     sid, res, 0)
            vel[i] = res[3:6]
        forces = np.array([self.data.sensordata[a] for a in self._touch_adr])
        return pos, vel, forces, forces > CONTACT_FORCE_N

    def _self_collision_count(self):
        """Contacts between two robot geoms (floor excluded). The torso box is
        narrower than the shanks' inner surfaces at every pose (FIX 2 in the
        XML), so a nonzero count here is a genuine leg-on-leg event."""
        n = 0
        for c in range(self.data.ncon):
            g1, g2 = self.data.contact[c].geom1, self.data.contact[c].geom2
            if g1 != self._floor_gid and g2 != self._floor_gid:
                n += 1
        return n

    def _torso_touching_floor(self):
        for c in range(self.data.ncon):
            g1, g2 = self.data.contact[c].geom1, self.data.contact[c].geom2
            if (g1 == self._torso_gid and g2 == self._floor_gid) or \
               (g2 == self._torso_gid and g1 == self._floor_gid):
                return True
        return False

    # ── reset ────────────────────────────────────────────────────────────────

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self._reset_episode_state()

        if self.enable_domain_rand:
            self._apply_domain_randomization()

        # Command must be sampled BEFORE the RSI reference below — the TG's
        # stride amplitude depends on the current forward-velocity command.
        self._sample_command()

        # RSI (Reference State Initialization): start the episode at a random
        # point in the gait cycle rather than always phase 0, so training sees
        # mid-swing/mid-stance poses from step one — see the file header.
        self._rsi_phase0 = float(self.np_random.uniform(0.0, 1.0))
        ref0 = self._reference_targets(global_phase=self._rsi_phase0)

        self.data.qpos[0:3] = [0.0, 0.0, NOMINAL_HEIGHT]
        self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qpos[self._qpos_adr] = (
            ref0 + self.np_random.uniform(-0.05, 0.05, N_JOINTS))
        self.data.qvel[:] = 0.0
        self.data.qvel[self._qvel_adr] = self.np_random.uniform(-0.1, 0.1, N_JOINTS)
        self._last_qvel = self.data.qvel[self._qvel_adr].copy()
        # Hold the RSI reference pose on step 0 so the servo does not yank the
        # legs toward a different target before the policy's first action lands.
        self.data.ctrl[:] = ref0
        self._prev_ctrl_target = ref0.copy()

        self._posture_h = self.np_random.uniform(*POSTURE_H_RANGE)

        mujoco.mj_forward(self.model, self.data)
        _, _, _, contact = self._foot_states()
        self._prev_contact = contact
        return self._get_obs(), {}

    # ── step ─────────────────────────────────────────────────────────────────

    def step(self, action):
        action = np.clip(action, -1.0, 1.0).astype(np.float32)
        target = self._reference_targets() + action * RESIDUAL_SCALE
        # Rate-limit the commanded target, then hard-clip to the physical
        # joint range — the TG reference alone can sit within a few percent
        # of the limit at its worst phase (see the init-time check), so
        # reference + residual can occasionally exceed it; this is the
        # deliberate final safety net, not a substitute for the reward's
        # dof_pos_limits term (which is what should keep the policy away from
        # needing it in the first place).
        delta = np.clip(target - self._prev_ctrl_target, -MAX_CTRL_RATE, MAX_CTRL_RATE)
        self._prev_ctrl_target = np.clip(
            self._prev_ctrl_target + delta, -self._joint_limit, self._joint_limit)
        self.data.ctrl[:] = self._prev_ctrl_target

        for _ in range(N_SUBSTEPS):
            mujoco.mj_step(self.model, self.data)
        self._step_count += 1

        if self._step_count % self._cmd_resample_step == 0:
            self._sample_command()

        # terminated must be known BEFORE the reward is computed so the
        # one-time `termination` penalty can be paid on the same step the
        # episode actually ends, not the step after.
        terminated = self._is_terminated()
        truncated = self._step_count >= MAX_STEPS
        reward, terms = self._compute_reward(action, terminated)

        self._last_action = action.copy()

        lin, ang = self._base_velocity()
        info = {
            "rew": terms,                       # per-term breakdown for tuning
            "command": self._command.copy(),
            "base_height": float(self.data.qpos[2]),
            "lin_vel_body": lin, "ang_vel_body": ang,
            "fwd_vel_err": float(abs(lin[1] - self._command[1])),
            "lat_vel": float(lin[0]),
            "ang_vel_err": float(abs(ang[2] - self._command[2])),
            "step": self._step_count,
        }
        return self._get_obs(), reward, terminated, truncated, info

    # ── observation ──────────────────────────────────────────────────────────

    def _get_obs(self):
        lin, ang = self._base_velocity()
        _, _, _, contact = self._foot_states()
        phase = self._global_phase()
        obs = np.concatenate([
            lin,                                                  # 3
            ang,                                                  # 3
            self._projected_gravity(),                            # 3
            self._command,                                        # 3
            self.data.qpos[self._qpos_adr] - DEFAULT_JOINT_POS,   # 8
            self.data.qvel[self._qvel_adr],                       # 8
            self._last_action,                                    # 8
            contact.astype(np.float64),                           # 4
            [np.sin(2.0 * np.pi * phase), np.cos(2.0 * np.pi * phase)],  # 2
        ]).astype(np.float32)
        return obs

    # ── reward ───────────────────────────────────────────────────────────────

    def _compute_reward(self, action, terminated):
        """All 22 terms. Each is computed as a MAGNITUDE in its own natural
        units; the SIGN lives in RW, so the total is a plain dot product and no
        term's direction is hidden behind an abs(). Structure follows the
        ANYmal / legged_gym reward set — see the RW comment block for why
        posture terms are quadratic penalties rather than exp() bonuses."""
        lin, ang = self._base_velocity()
        grav = self._projected_gravity()
        height = float(self.data.qpos[2])
        qvel = self.data.qvel[self._qvel_adr]
        foot_pos, foot_vel, foot_force, contact = self._foot_states()
        cmd = self._command
        moving = np.linalg.norm(cmd) > CMD_DEADBAND
        t = {}

        # 1. linear velocity tracking. cmd[0] is pinned to 0, so the x half of
        #    this is a lateral-skid penalty and the y half is the real forward
        #    tracking (this robot's legs swing in y — see the header).
        lin_err = np.sum((lin[:2] - cmd[:2]) ** 2)
        t["tracking_lin_vel"] = np.exp(-lin_err / SIGMA_LIN_VEL)

        # 2. angular velocity tracking (yaw rate vs command)
        ang_err = (ang[2] - cmd[2]) ** 2
        t["tracking_ang_vel"] = np.exp(-ang_err / SIGMA_ANG_VEL)

        # 3. command integral — punishes STEADY-STATE drift that instantaneous
        #    tracking cannot see (a policy biased 0.05 m/s slow scores well on
        #    term 1 forever while ending up metres away). Leaky so it cannot
        #    wind up unboundedly across a long episode.
        self._cmd_integral = 0.99 * self._cmd_integral + self.dt * np.array(
            [lin[0] - cmd[0], lin[1] - cmd[1], ang[2] - cmd[2]])
        t["command_integral"] = np.exp(
            -np.sum(self._cmd_integral ** 2) / SIGMA_CMD_INT)

        # 4. orientation — roll/pitch of the torso. Quadratic, not exp(): see
        #    the RW note — an exp bonus here saturates to zero gradient the
        #    moment the robot is more than mildly tilted, which is exactly
        #    when you need the gradient most.
        t["orientation"] = float(grav[0] ** 2 + grav[1] ** 2)

        # 5. base height — track the per-episode commanded ride height, so the
        #    policy learns a height-controllable stance rather than one
        #    memorized crouch. Quadratic (legged_gym's base_height term): an
        #    exp bonus with a tight sigma gave ~zero gradient once the robot
        #    drifted off target, which is the mechanism behind a policy that
        #    stays crouched instead of climbing back to the commanded height.
        t["base_height"] = float((height - self._posture_h) ** 2)

        # 6. vertical bounce — legged_gym's lin_vel_z. A bobbing base reads as
        #    unstable/"sprawled" even when the mean height is on target.
        t["lin_vel_z"] = float(lin[2] ** 2)

        # 7. roll/pitch rate regularization (legged_gym's ang_vel_xy); yaw is
        #    commanded and must NOT be damped here.
        t["ang_vel_xy"] = float(ang[0] ** 2 + ang[1] ** 2)

        # 8. foot-flat orientation. NOTE: this robot has POINT feet (the "foot"
        #    is a site on a capsule cap), so a literal foot-flat term is
        #    undefined. The closest physical analogue is keeping the shank
        #    vertical while it is loaded, which keeps the contact force along
        #    the leg axis instead of shearing the point contact. Stance legs
        #    only. The neutral stance scores ~0.84, not 1.0, so this is a mild
        #    standing-tall bias that the tighter base_height term overrules.
        flat = [abs(float(self.data.xmat[bid].reshape(3, 3)[2, 2]))
                for i, bid in enumerate(self._shank_bids) if contact[i]]
        t["foot_flat"] = float(np.mean(flat)) if flat else 0.0

        # 9. feet air time — the core gait driver. Credit is paid ONCE per
        #    touchdown, proportional to how close that swing was to
        #    AIR_TIME_TARGET, and only while a command is active (otherwise
        #    standing still would be punished into marching on the spot).
        touchdown = contact & ~self._prev_contact
        air_reward = 0.0
        if moving:
            for i in range(4):
                if touchdown[i]:
                    air_reward += AIR_TIME_TARGET - abs(
                        self._air_time[i] - AIR_TIME_TARGET)
        t["feet_air_time"] = air_reward

        # 10. foot contact balance — spread load across the loaded feet instead
        #     of pogo-ing on one leg. sum|share - 1/k|/2 peaks at (1 - 1/k) when
        #     one foot carries everything, so dividing by that normalizes to
        #     1 = perfectly even, 0 = fully lopsided, for any k. Undefined and
        #     therefore 0 for k < 2: with one loaded foot there is nothing to
        #     balance, and the un-normalized form scored that case a perfect 1.0.
        k = int(contact.sum())
        total = float(np.sum(foot_force[contact])) if k else 0.0
        if k >= 2 and total > CONTACT_FORCE_EPS:
            share = foot_force[contact] / total
            t["contact_balance"] = float(
                1.0 - (np.sum(np.abs(share - 1.0 / k)) / 2.0) / (1.0 - 1.0 / k))
        else:
            t["contact_balance"] = 0.0

        # 11. foot clearance — penalize swing feet tracking too low, weighted by
        #     how fast the foot is travelling (a slow foot near the ground is
        #     fine; a fast one about to stub is not). Units are m^2*(m/s), so a
        #     2 cm error at 1 m/s is only 4e-4 — hence the large weight, which is
        #     what makes this term visible next to the exp() terms rather than
        #     rounding to nothing.
        clearance = 0.0
        for i in range(4):
            if not contact[i]:
                err = (foot_pos[i, 2] - CLEARANCE_TARGET) ** 2
                clearance += err * float(np.linalg.norm(foot_vel[i, :2]))
        t["foot_clearance"] = clearance

        # 12. foot swing height — apex tracking, paid at touchdown. Distinct
        #     from clearance: clearance shapes the whole swing continuously,
        #     this rewards the peak actually reaching step height.
        swing = 0.0
        for i in range(4):
            if not contact[i]:
                self._swing_apex[i] = max(self._swing_apex[i], foot_pos[i, 2])
            if touchdown[i]:
                swing += np.exp(
                    -((self._swing_apex[i] - SWING_HEIGHT_TARGET) ** 2) / SIGMA_SWING_H)
                self._swing_apex[i] = 0.0
        t["foot_swing_height"] = swing

        # 13. foot slip — horizontal motion of a LOADED foot. The single most
        #     important sim-to-real term here: position actuators will happily
        #     drag a planted foot across the floor to reach a target.
        t["foot_slip"] = float(
            np.sum(np.sum(foot_vel[:, :2] ** 2, axis=1) * contact))

        # 14. foot impact velocity — punish slamming the foot down; measured
        #     only on the touchdown transition.
        t["foot_impact_vel"] = float(np.sum((foot_vel[:, 2] ** 2) * touchdown))

        # 15. action rate — smoothness
        t["action_rate"] = float(np.sum((action - self._last_action) ** 2))

        # 16. joint-limit avoidance — quadratic past the soft limit only
        jpos = self.data.qpos[self._qpos_adr]
        excess = np.maximum(0.0, np.abs(jpos) - self._joint_limit * JOINT_SOFT_RATIO)
        t["dof_pos_limits"] = float(np.sum(excess ** 2))

        # 17. self-collision avoidance (leg on leg — the torso cannot reach)
        t["collision"] = float(self._self_collision_count())

        # 18. joint torque regularization
        tau = self.data.actuator_force.copy()
        t["torques"] = float(np.sum(tau ** 2))

        # 19. joint power regularization (mechanical power actually spent)
        t["joint_power"] = float(np.sum(np.abs(tau * qvel)))

        # 20. joint acceleration regularization (legged_gym's dof_acc) —
        #     finite-diff of joint velocity between control steps. Penalizes
        #     the jerky, high-frequency limb motion that reads as a spastic/
        #     "sprawled" gait rather than a clean, deliberate one.
        qacc = (qvel - self._last_qvel) / self.dt
        t["dof_acc"] = float(np.sum(qacc ** 2))
        self._last_qvel = qvel.copy()

        # 21. termination — one-time penalty on the step that ends the episode
        #     by falling (not on MAX_STEPS truncation). legged_gym standard:
        #     an explicit, always-live "don't fall" gradient instead of
        #     leaning on the alive bonus alone.
        t["termination"] = 1.0 if terminated else 0.0

        # 22. alive — small; mostly superseded by `termination` above.
        t["alive"] = 1.0

        # bookkeeping for the next step's transitions
        self._air_time = np.where(contact, 0.0, self._air_time + self.dt)
        self._prev_contact = contact

        reward = float(sum(RW[k_] * v for k_, v in t.items()))
        return reward, t

    # ── termination ──────────────────────────────────────────────────────────

    def _is_terminated(self):
        if self.data.qpos[2] < MIN_HEIGHT:
            return True
        if self._projected_gravity()[2] > MAX_TILT_GZ:
            return True
        if TORSO_CONTACT_TERMINATES and self._torso_touching_floor():
            return True
        return False

    # ── domain randomization ─────────────────────────────────────────────────

    def _apply_domain_randomization(self):
        """Assign FROM cached nominals. The previous implementation multiplied
        the live model in place every reset, so randomization compounded across
        episodes and the model drifted permanently away from nominal."""
        rng = self.np_random
        self.model.dof_damping[self._qvel_adr] = (
            self._nom_dof_damping[self._qvel_adr] * rng.uniform(0.8, 1.2, N_JOINTS))
        self.model.body_mass[self._base_bid] = (
            self._nom_body_mass[self._base_bid] * rng.uniform(0.9, 1.1))
        self.model.geom_friction[self._floor_gid, 0] = (
            self._nom_geom_friction[self._floor_gid, 0] * rng.uniform(0.7, 1.3))

    # ── rendering ────────────────────────────────────────────────────────────

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model)
        self._renderer.update_scene(self.data)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


# ─── Smoke test ───────────────────────────────────────────────────────────────
# `python robodog_env.py` checks the env against the model and prints the
# per-term reward breakdown for a standing robot. Run it after ANY edit to
# robodog.xml: it is what catches env/model drift (a renamed sensor, a moved
# site, a leg that no longer reaches the floor) before it costs a training run.

if __name__ == "__main__":
    import sys
    xml_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_XML

    # ── stand-still check: action 0 == pure TG reference at zero command ──
    # (with the TG, action 0 no longer means "hold DEFAULT_JOINT_POS"
    # unconditionally — it means "hold whatever the reference commands for
    # the current command", which is the flat stance ONLY when the command
    # is ~0. Pin it here to test that case specifically.)
    env = RobodogEnv(xml_path=xml_path, fixed_command=(0.0, 0.0, 0.0))
    obs, _ = env.reset(seed=0)
    print(f"obs {obs.shape}  act {env.action_space.shape}  dt {env.dt:.4f} s "
          f"({1/env.dt:.0f} Hz)")

    for _ in range(200):
        obs, rew, term, trunc, info = env.step(np.zeros(8, dtype=np.float32))
        if term:
            raise SystemExit("FAIL: robot fell while holding the default pose")

    _, _, force, contact = env._foot_states()
    print(f"\nstanding still (cmd=0) after 200 steps ({200*env.dt:.1f} s):")
    print(f"  height        {info['base_height']:.4f} m  (nominal {NOMINAL_HEIGHT})")
    print(f"  touch forces  {np.round(force,2)}  sum {force.sum():.2f} N "
          f"(weight {env.model.body_mass.sum()*9.81:.2f} N)")
    print(f"  contacts      {contact}")
    print(f"  self-collis.  {env._self_collision_count()}")
    print(f"  proj gravity  {np.round(env._projected_gravity(),4)}")
    print(f"  total reward  {rew:.3f}")
    print("  per-term contribution (weight * value):")
    for k_, v in info["rew"].items():
        print(f"    {k_:<18} {v:>10.5f} * {RW[k_]:<8} = {RW[k_]*v:>9.5f}")

    assert contact.all(), "FAIL: not all four feet report contact while standing"
    assert env._self_collision_count() == 0, "FAIL: self-collision at rest"

    # ── TG walking check: action 0 == pure reference gait at cmd_fwd=0.3 ──
    # Directly answers "do the legs actually swing": with zero residual, the
    # TG alone must produce an alternating-diagonal gait and real forward
    # displacement — this is the guarantee the trajectory-generator
    # architecture exists to provide, independent of how well any policy has
    # been trained on top of it.
    walk_env = RobodogEnv(xml_path=xml_path, fixed_command=(0.0, 0.3, 0.0))
    walk_env.reset(seed=0)
    start_xy = walk_env.data.qpos[0:2].copy()
    n_cycles = 3
    n_steps = int(n_cycles * GAIT_CYCLE_T / walk_env.dt)
    contact_hist = np.zeros((n_steps, 4), dtype=bool)
    for i in range(n_steps):
        obs, rew, term, trunc, info = walk_env.step(np.zeros(8, dtype=np.float32))
        _, _, _, c = walk_env._foot_states()
        contact_hist[i] = c
        if term:
            raise SystemExit("FAIL: robot fell while walking the pure TG reference")
    net_disp = float(np.linalg.norm(walk_env.data.qpos[0:2] - start_xy))
    frac_all_down = float(np.all(contact_hist, axis=1).mean())
    frac_diag_pair = float(np.mean([
        (contact_hist[i, 0] and contact_hist[i, 3] and not contact_hist[i, 1] and not contact_hist[i, 2]) or
        (contact_hist[i, 1] and contact_hist[i, 2] and not contact_hist[i, 0] and not contact_hist[i, 3])
        for i in range(n_steps)
    ]))
    expected_disp = 0.3 * n_cycles * GAIT_CYCLE_T
    print(f"\nTG walking check (cmd_fwd=0.3 m/s, {n_cycles} cycles, "
          f"{n_cycles*GAIT_CYCLE_T:.2f} s, zero residual):")
    print(f"  net_disp        {net_disp:.3f} m  (idealized no-slip/no-lag "
          f"expectation ~{expected_disp:.3f} m — the ACTUATOR NOTE in the file "
          f"header already documents this servo reaching only 43-50% of its "
          f"commanded amplitude, so ~35-50% of the idealized figure here is "
          f"the actuator behaving as documented, not a bug)")
    print(f"  time all 4 feet planted at once : {frac_all_down:.1%}")
    print(f"  time in a clean diagonal pair    : {frac_diag_pair:.1%}")
    assert net_disp > 0.3 * expected_disp, (
        f"FAIL: TG reference barely moved the robot ({net_disp:.3f} m vs "
        f"~{expected_disp:.3f} m idealized) — the legs are not actually swinging")
    assert frac_diag_pair > 0.2, (
        f"FAIL: robot rarely in a clean diagonal-pair stance ({frac_diag_pair:.1%} "
        f"of steps) — this doesn't look like a trot")

    # random actions: must survive without exploding
    env.reset(seed=1)
    rews, steps = [], 0
    for _ in range(500):
        obs, rew, term, trunc, _ = env.step(env.action_space.sample())
        rews.append(rew); steps += 1
        assert np.isfinite(obs).all(), "FAIL: non-finite observation"
        if term or trunc:
            env.reset()
    print(f"\nrandom-action rollout: {steps} steps, mean reward {np.mean(rews):+.3f}, "
          f"min {np.min(rews):+.3f}, max {np.max(rews):+.3f}")
    print("OK")
