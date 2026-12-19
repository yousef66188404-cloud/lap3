"""Forward / inverse kinematics of the Lab 3 four-joint arm.

Only the Python standard library is used, so the maths can be tested on any
machine (``python3 -m pytest test``) without ROS installed.

Dimensions (handout, Figure 1), in metres
-----------------------------------------
    H_BASE = 0.071   working plane  -> joint1 (base yaw)
    L1     = 0.100   joint1         -> joint2 (shoulder pitch), vertical
    L2     = 0.128   joint2         -> joint3 (elbow pitch)
    L3     = 0.070   joint3         -> joint4 (wrist pitch)
    L_EE   = 0.110   joint4         -> gripper tip (end effector)

Joint conventions (same as the URDF)
------------------------------------
    joint1 : rotation about +z (yaw).
    joint2-4: rotation about -y, so a positive angle raises the link.
    All joints zero -> arm stretched horizontally along +x.
    Limits: +-90 deg (a 0-180 deg hobby servo, 90 deg = joint zero).

Denavit-Hartenberg table (standard / distal convention)
-------------------------------------------------------
    i | a_i  | alpha_i | d_i         | theta_i
    1 | 0    | +90 deg | H_BASE + L1 | q1
    2 | L2   |   0     | 0           | q2
    3 | L3   |   0     | 0           | q3
    4 | L_EE |   0     | 0           | q4
"""
import math

H_BASE = 0.071
L1 = 0.100
L2 = 0.128
L3 = 0.070
L_EE = 0.110
H_SHOULDER = H_BASE + L1          # 0.171 m: height of the shoulder axis

ARM_JOINTS = ['joint1', 'joint2', 'joint3', 'joint4']
JOINT_MIN = -math.pi / 2
JOINT_MAX = math.pi / 2

# (a, alpha, d) per row; theta is the joint variable.
DH_PARAMS = [
    (0.0, math.pi / 2, H_SHOULDER),
    (L2, 0.0, 0.0),
    (L3, 0.0, 0.0),
    (L_EE, 0.0, 0.0),
]


class IKError(Exception):
    """The requested point cannot be reached."""


# --------------------------------------------------------------------------
# Forward kinematics
# --------------------------------------------------------------------------
def dh_transform(a, alpha, d, theta):
    """Homogeneous transform  T(i-1 -> i) = Rz(theta) Tz(d) Tx(a) Rx(alpha)."""
    ct, st = math.cos(theta), math.sin(theta)
    ca, sa = math.cos(alpha), math.sin(alpha)
    return [[ct, -st * ca, st * sa, a * ct],
            [st, ct * ca, -ct * sa, a * st],
            [0.0, sa, ca, d],
            [0.0, 0.0, 0.0, 1.0]]


def _mul(A, B):
    return [[sum(A[r][k] * B[k][c] for k in range(4)) for c in range(4)]
            for r in range(4)]


def fk_transforms(q):
    """List [T01, T02, T03, T04] (frame 4 = gripper tip, so T4E = identity)."""
    T = [[1.0 if r == c else 0.0 for c in range(4)] for r in range(4)]
    frames = []
    for (a, alpha, d), theta in zip(DH_PARAMS, q):
        T = _mul(T, dh_transform(a, alpha, d, theta))
        frames.append(T)
    return frames


def fk(q):
    """Joint angles [q1, q2, q3, q4] (rad) -> tip position (x, y, z) in m."""
    T = fk_transforms(q)[-1]
    return (T[0][3], T[1][3], T[2][3])


def fk_geometric(q):
    """Closed-form version of fk() (used to cross-check the DH product)."""
    q1, q2, q3, q4 = q
    r = L2 * math.cos(q2) + L3 * math.cos(q2 + q3) + L_EE * math.cos(q2 + q3 + q4)
    z = (H_SHOULDER + L2 * math.sin(q2) + L3 * math.sin(q2 + q3)
         + L_EE * math.sin(q2 + q3 + q4))
    return (r * math.cos(q1), r * math.sin(q1), z)


def joint_points(q):
    """Base, shoulder, elbow, wrist and tip positions, for plotting."""
    pts = [(0.0, 0.0, 0.0), (0.0, 0.0, H_BASE), (0.0, 0.0, H_SHOULDER)]
    for T in fk_transforms(q)[1:]:
        pts.append((T[0][3], T[1][3], T[2][3]))
    return pts


# --------------------------------------------------------------------------
# Inverse kinematics
# --------------------------------------------------------------------------
def _norm_angle(a):
    return math.atan2(math.sin(a), math.cos(a))


def ik_fixed_pitch(x, y, z, pitch, elbow='up', flip_base=False):
    """Analytical IK when the gripper pitch is fixed.

    pitch : angle of the gripper from the horizontal (rad); -pi/2 = pointing
            straight down.
    elbow : 'up' or 'down' branch of the two-link sub-problem.
    flip_base : use the second yaw solution (q1 + pi, arm reaching backwards).
    Returns [q1, q2, q3, q4]; raises IKError if the wrist is out of reach.
    """
    q1 = math.atan2(y, x)
    r = math.hypot(x, y)
    if flip_base:
        q1 = _norm_angle(q1 + math.pi)
        r = -r

    # 1) wrist centre in the arm plane, relative to the shoulder axis
    rw = r - L_EE * math.cos(pitch)
    zw = (z - H_SHOULDER) - L_EE * math.sin(pitch)
    D = math.hypot(rw, zw)
    if D > L2 + L3:
        raise IKError(f'wrist is {D * 1000:.1f} mm from the shoulder, '
                      f'more than L2+L3 = {(L2 + L3) * 1000:.0f} mm')
    if D < abs(L2 - L3):
        raise IKError(f'wrist is {D * 1000:.1f} mm from the shoulder, '
                      f'less than |L2-L3| = {abs(L2 - L3) * 1000:.0f} mm')

    # 2) elbow from the law of cosines
    cos_q3 = (D * D - L2 * L2 - L3 * L3) / (2.0 * L2 * L3)
    cos_q3 = min(1.0, max(-1.0, cos_q3))
    q3 = math.acos(cos_q3)          # 0..pi  -> elbow-down
    if elbow == 'up':
        q3 = -q3                    # negative elbow angle -> elbow above the line

    # 3) shoulder
    q2 = math.atan2(zw, rw) - math.atan2(L3 * math.sin(q3), L2 + L3 * math.cos(q3))

    # 4) wrist closes the pitch:  q2 + q3 + q4 = pitch
    q4 = pitch - q2 - q3
    return [q1, _norm_angle(q2), q3, _norm_angle(q4)]


def in_limits(q, lo=JOINT_MIN, hi=JOINT_MAX, eps=1e-9):
    return all(lo - eps <= a <= hi + eps for a in q)


def ik(x, y, z, preferred_pitch=-math.pi / 2, step_deg=1.0, singular_eps=1e-3):
    """Target point (m) -> joint angles [q1..q4] (rad).

    A point fixes 3 numbers but the arm has 4 joints, so the gripper pitch is
    free.  The solver scans pitches outward from ``preferred_pitch`` (straight
    down is best for picking), tries elbow-up then elbow-down, and finally the
    flipped base solution.  The first candidate that is inside the joint
    limits and not at the stretched-elbow singularity (q3 = 0) is returned.
    """
    if not all(math.isfinite(v) for v in (x, y, z)):
        raise IKError('target must be finite')
    if z < 0.0:
        raise IKError(f'z = {z:.3f} m is under the working plane')
    if math.hypot(x, y) < 1e-6:
        raise IKError('target lies on the base axis (yaw singularity)')

    pitches = [preferred_pitch]
    n = int(round(180.0 / step_deg))
    for k in range(1, n + 1):
        d = math.radians(k * step_deg)
        pitches += [preferred_pitch + d, preferred_pitch - d]

    reason = 'no solution inside the joint limits'
    for flip in (False, True):
        for pitch in pitches:
            for elbow in ('up', 'down'):
                try:
                    q = ik_fixed_pitch(x, y, z, pitch, elbow, flip)
                except IKError as err:
                    reason = str(err)
                    continue
                if abs(q[2]) < singular_eps:
                    continue                     # elbow singularity
                if in_limits(q):
                    return q
    raise IKError(f'({x:.3f}, {y:.3f}, {z:.3f}) m is unreachable: {reason}')


def distance_mm(p, q):
    """Euclidean distance between two points (m) in whole millimetres."""
    return int(round(math.dist(p, q) * 1000.0))
