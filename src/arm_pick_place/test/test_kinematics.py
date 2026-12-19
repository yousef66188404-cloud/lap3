"""FK / IK unit tests.  Run without ROS:  python3 -m pytest test -v"""
import math
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import arm_kinematics as kin  # noqa: E402

HANDOUT_PICK = (0.10, 0.00, 0.20)
HANDOUT_DROP = (0.20, 0.10, 0.05)


def test_fk_home_position():
    """Hint 7: all-zero joints -> arm stretched along +x at shoulder height."""
    x, y, z = kin.fk([0.0, 0.0, 0.0, 0.0])
    assert x == pytest.approx(kin.L2 + kin.L3 + kin.L_EE)   # 0.308 m
    assert y == pytest.approx(0.0)
    assert z == pytest.approx(kin.H_BASE + kin.L1)           # 0.171 m


def test_fk_straight_up():
    """Shoulder at +90 deg: whole arm vertical above the base."""
    x, y, z = kin.fk([0.0, math.pi / 2, 0.0, 0.0])
    assert x == pytest.approx(0.0, abs=1e-12)
    assert z == pytest.approx(kin.H_SHOULDER + kin.L2 + kin.L3 + kin.L_EE)


def test_dh_product_equals_closed_form():
    rng = random.Random(11)
    for _ in range(1000):
        q = [rng.uniform(kin.JOINT_MIN, kin.JOINT_MAX) for _ in range(4)]
        assert kin.fk(q) == pytest.approx(kin.fk_geometric(q), abs=1e-12)


def test_ik_of_fk_returns_theta():
    """Hint 7: IK(FK(theta)) == theta (same pitch and elbow branch)."""
    rng = random.Random(12)
    done = 0
    while done < 1000:
        q = [rng.uniform(-1.4, 1.4), rng.uniform(-1.4, 1.4),
             rng.uniform(-1.5, -0.05), rng.uniform(-1.4, 1.4)]
        r = kin.fk_geometric(q)
        if math.hypot(r[0], r[1]) < 0.01:
            continue
        reach = (kin.L2 * math.cos(q[1]) + kin.L3 * math.cos(q[1] + q[2])
                 + kin.L_EE * math.cos(q[1] + q[2] + q[3]))
        if reach <= 0.01:          # would need the flipped-base branch
            continue
        pitch = q[1] + q[2] + q[3]
        q_back = kin.ik_fixed_pitch(*kin.fk(q), pitch, elbow='up')
        assert q_back == pytest.approx(q, abs=1e-9)
        done += 1


def test_ik_solution_lands_on_target():
    """FK(IK(p)) == p for random reachable points, and limits respected."""
    rng = random.Random(13)
    checked = 0
    for _ in range(3000):
        q = [rng.uniform(kin.JOINT_MIN, kin.JOINT_MAX) for _ in range(4)]
        p = kin.fk(q)
        if p[2] < 0 or math.hypot(p[0], p[1]) < 0.02:
            continue
        sol = kin.ik(*p)
        assert kin.in_limits(sol)
        assert math.dist(kin.fk(sol), p) < 1e-9
        checked += 1
    assert checked > 1500


@pytest.mark.parametrize('target', [HANDOUT_PICK, HANDOUT_DROP])
def test_handout_goals_are_solved(target):
    q = kin.ik(*target)
    assert kin.in_limits(q)
    assert kin.distance_mm(kin.fk(q), target) == 0


@pytest.mark.parametrize('target', [
    (0.60, 0.00, 0.10),    # r > L2 + L3 + gripper
    (0.00, 0.00, 0.20),    # on the yaw axis
    (0.10, 0.00, -0.05),   # below the table
])
def test_unreachable_targets_raise(target):
    with pytest.raises(kin.IKError):
        kin.ik(*target)


def test_distance_mm():
    assert kin.distance_mm((0, 0, 0), (0.003, 0.004, 0)) == 5
