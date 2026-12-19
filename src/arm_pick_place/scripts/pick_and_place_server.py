#!/usr/bin/env python3
"""Lab 3 - autonomous pick-and-place action server.

  Action server : /pick_and_place                      (arm_pick_place/action/PickAndPlace)
  Publishes     : /arm_controller/joint_trajectory     (joint1..joint4, same as Lab 2)
                  /gripper_controller/joint_trajectory (gripper_joint)
                  /pick_and_place/markers              (RViz: targets + FK tip path)
  Subscribes    : /joint_states                        (FK -> current tip position)

State machine (feedback.status)
  0  moving to object   IK(pick_pose) -> trajectory, feedback = FK distance (mm)
  1  gripping           close gripper, feedback distance = 0
  2  moving the object  IK(drop_pose) -> trajectory, feedback = FK distance (mm)
  3  dropping           open gripper,  feedback distance = 0
  done                  result.success = True

Feedback is sent by a ROS timer (10 Hz by default) while a goal is running.
Arrival = FK(/joint_states) within `position_tolerance` of the target.
Unreachable poses abort the goal with success=False before the arm moves.

Bonus: with use_moveit:=true each joint goal from our IK is planned by
MoveIt 2 (move_group, /move_action, plan only) and the planned trajectory is
published on the same /arm_controller/joint_trajectory topic.
"""
import math
import threading
import time

import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node

from builtin_interfaces.msg import Duration
from geometry_msgs.msg import Point
from sensor_msgs.msg import JointState
from std_msgs.msg import ColorRGBA
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from visualization_msgs.msg import Marker, MarkerArray

from arm_kinematics import ARM_JOINTS, IKError, distance_mm, fk, ik
from arm_pick_place.action import PickAndPlace

MOVING_TO_OBJECT = 0
GRIPPING = 1
MOVING_OBJECT = 2
DROPPING = 3
STATUS_TEXT = {
    MOVING_TO_OBJECT: 'moving to object',
    GRIPPING: 'gripping the object',
    MOVING_OBJECT: 'moving the object',
    DROPPING: 'dropping the object',
}


def seconds_to_duration(seconds):
    sec = int(seconds)
    return Duration(sec=sec, nanosec=int(round((seconds - sec) * 1e9)))


class Aborted(Exception):
    """Raised inside the sequence to stop the goal (cancel, timeout, ...)."""


class PickAndPlaceServer(Node):

    def __init__(self):
        super().__init__('pick_and_place_server')

        # ---------------- parameters ----------------
        self.declare_parameter('position_tolerance', 0.010)   # m
        self.declare_parameter('joint_speed', 0.5)            # rad/s
        self.declare_parameter('min_move_time', 2.0)          # s
        self.declare_parameter('move_timeout', 8.0)           # s extra after the trajectory
        self.declare_parameter('gripper_joint', 'gripper_joint')
        self.declare_parameter('gripper_open', 0.6)           # rad (jaw hinge, V open)
        self.declare_parameter('gripper_closed', 0.25)        # rad (jaw closed on the object)
        self.declare_parameter('gripper_time', 1.0)           # s
        self.declare_parameter('gripper_tolerance', 0.05)     # rad
        self.declare_parameter('gripper_timeout', 3.0)        # s
        self.declare_parameter('feedback_rate', 10.0)         # Hz
        self.declare_parameter('use_moveit', False)
        self.declare_parameter('moveit_group', 'arm')

        self._cb = ReentrantCallbackGroup()
        self._lock = threading.Lock()
        self._joints = {}            # latest /joint_states
        self._busy = False
        self._goal = None            # active goal handle
        self._status = None          # current phase
        self._target = None          # current target point (m) or None
        self._targets = []           # pick and drop points, for RViz
        self._path = []              # FK tip path, for RViz

        # ---------------- ROS interfaces ----------------
        self._arm_pub = self.create_publisher(
            JointTrajectory, '/arm_controller/joint_trajectory', 10)
        self._grip_pub = self.create_publisher(
            JointTrajectory, '/gripper_controller/joint_trajectory', 10)
        self._marker_pub = self.create_publisher(
            MarkerArray, '/pick_and_place/markers', 10)
        self.create_subscription(
            JointState, '/joint_states', self._on_joint_states, 20,
            callback_group=self._cb)
        self.create_timer(1.0 / self._p('feedback_rate'), self._on_timer,
                          callback_group=self._cb)

        self._moveit = None
        if self._p('use_moveit'):
            from moveit_msgs.action import MoveGroup
            from rclpy.action import ActionClient
            self._moveit = ActionClient(self, MoveGroup, '/move_action',
                                        callback_group=self._cb)
            self.get_logger().info('MoveIt 2 planning is ON (/move_action)')

        self._server = ActionServer(
            self, PickAndPlace, '/pick_and_place',
            execute_callback=self._execute,
            goal_callback=self._on_goal,
            cancel_callback=lambda _req: CancelResponse.ACCEPT,
            callback_group=self._cb)
        self.get_logger().info('Action server ready on /pick_and_place')

    # ------------------------------------------------------------------ utils
    def _p(self, name):
        return self.get_parameter(name).value

    def _on_joint_states(self, msg):
        with self._lock:
            for name, pos in zip(msg.name, msg.position):
                self._joints[name] = pos

    def _arm_angles(self):
        with self._lock:
            try:
                return [self._joints[j] for j in ARM_JOINTS]
            except KeyError:
                return None

    def _tip(self):
        """Current end-effector position from FK on /joint_states."""
        q = self._arm_angles()
        return None if q is None else fk(q)

    # --------------------------------------------------------------- feedback
    def _set_phase(self, status, target=None):
        with self._lock:
            self._status, self._target = status, target
        self.get_logger().info(f'status {status}: {STATUS_TEXT[status]}')
        self._send_feedback()

    def _send_feedback(self):
        with self._lock:
            goal, status, target = self._goal, self._status, self._target
        if goal is None or status is None or not goal.is_active:
            return
        fb = PickAndPlace.Feedback()
        fb.status = status
        tip = self._tip()
        if target is None or tip is None:
            fb.distance = 0                      # gripping / dropping phases
        else:
            fb.distance = distance_mm(tip, target)
        goal.publish_feedback(fb)

    def _on_timer(self):
        self._send_feedback()
        self._publish_markers()

    def _publish_markers(self):
        tip = self._tip()
        if tip is None or not self._targets:
            return
        if self._goal is not None and (
                not self._path or math.dist(self._path[-1], tip) > 0.002):
            self._path.append(tip)
        out = MarkerArray()
        colours = [(0.10, 0.45, 0.85), (0.95, 0.50, 0.10)]   # pick blue, drop orange
        for i, (p, c) in enumerate(zip(self._targets, colours)):
            m = Marker(ns='targets', id=i, type=Marker.SPHERE, action=Marker.ADD)
            m.header.frame_id = 'base_link'
            m.pose.position = Point(x=p[0], y=p[1], z=p[2])
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = 0.02
            m.color = ColorRGBA(r=c[0], g=c[1], b=c[2], a=0.9)
            out.markers.append(m)
        line = Marker(ns='tip_path', id=0, type=Marker.LINE_STRIP, action=Marker.ADD)
        line.header.frame_id = 'base_link'
        line.pose.orientation.w = 1.0
        line.scale.x = 0.004
        line.color = ColorRGBA(r=0.10, g=0.80, b=0.30, a=1.0)
        pts = self._path if len(self._path) > 1 else [tip, tip]
        line.points = [Point(x=p[0], y=p[1], z=p[2]) for p in pts]
        out.markers.append(line)
        self._marker_pub.publish(out)

    # ------------------------------------------------------------------ goals
    def _on_goal(self, _goal_request):
        with self._lock:
            if self._busy:
                self.get_logger().warn('Goal rejected: a pick-and-place is already running')
                return GoalResponse.REJECT
            self._busy = True
        return GoalResponse.ACCEPT

    def _execute(self, goal_handle):
        with self._lock:
            self._goal = goal_handle
        result = PickAndPlace.Result()
        result.success = False
        try:
            self._run(goal_handle)
            result.success = True
        except (Aborted, IKError, RuntimeError) as err:
            self.get_logger().error(f'Goal aborted: {err}')
        finally:
            with self._lock:
                self._goal, self._status, self._target = None, None, None
                self._busy = False

        if result.success:
            goal_handle.succeed()
            self.get_logger().info('Pick-and-place finished: success=True')
        elif goal_handle.is_cancel_requested:
            goal_handle.canceled()
        else:
            goal_handle.abort()
        return result

    def _run(self, goal_handle):
        req = goal_handle.request
        pick = (req.pick_pose.position.x, req.pick_pose.position.y, req.pick_pose.position.z)
        drop = (req.drop_pose.position.x, req.drop_pose.position.y, req.drop_pose.position.z)

        # Solve both IK problems first: never pick up something we cannot drop.
        q_pick = ik(*pick)
        q_drop = ik(*drop)
        self.get_logger().info(f'IK pick  {pick} -> {self._fmt(q_pick)} rad')
        self.get_logger().info(f'IK drop  {drop} -> {self._fmt(q_drop)} rad')

        self._wait_for_joint_states(goal_handle)
        self._targets, self._path = [pick, drop], []
        self._command_gripper(self._p('gripper_open'))       # start open

        # status 0 - moving to object
        self._set_phase(MOVING_TO_OBJECT, pick)
        self._move_arm(goal_handle, q_pick, pick)
        # status 1 - gripping
        self._set_phase(GRIPPING)
        self._actuate_gripper(goal_handle, self._p('gripper_closed'))
        # status 2 - moving the object
        self._set_phase(MOVING_OBJECT, drop)
        self._move_arm(goal_handle, q_drop, drop)
        # status 3 - dropping
        self._set_phase(DROPPING)
        self._actuate_gripper(goal_handle, self._p('gripper_open'))

    # ----------------------------------------------------------------- motion
    @staticmethod
    def _fmt(q):
        return '[' + ', '.join(f'{a:+.3f}' for a in q) + ']'

    def _check_cancel(self, goal_handle):
        if goal_handle.is_cancel_requested:
            raise Aborted('canceled by the client')

    def _wait_for_joint_states(self, goal_handle, timeout=5.0):
        t_end = time.monotonic() + timeout
        while self._arm_angles() is None:
            self._check_cancel(goal_handle)
            if time.monotonic() > t_end:
                raise Aborted('no /joint_states received for joint1..joint4')
            time.sleep(0.05)

    def _direct_trajectory(self, q_goal):
        q_now = self._arm_angles()
        biggest = max(abs(g - c) for g, c in zip(q_goal, q_now))
        t = max(self._p('min_move_time'), biggest / self._p('joint_speed'))
        msg = JointTrajectory()
        msg.joint_names = list(ARM_JOINTS)
        pt = JointTrajectoryPoint()
        pt.positions = [float(a) for a in q_goal]
        pt.velocities = [0.0] * len(ARM_JOINTS)
        pt.time_from_start = seconds_to_duration(t)
        msg.points = [pt]
        return msg, t

    def _moveit_trajectory(self, q_goal):
        """Bonus: plan to the IK joint goal with MoveIt 2 (plan only)."""
        from moveit_msgs.action import MoveGroup
        from moveit_msgs.msg import Constraints, JointConstraint, MoveItErrorCodes
        if not self._moveit.wait_for_server(timeout_sec=10.0):
            raise RuntimeError('MoveIt /move_action is not available')
        goal = MoveGroup.Goal()
        goal.request.group_name = self._p('moveit_group')
        goal.request.num_planning_attempts = 5
        goal.request.allowed_planning_time = 5.0
        goal.request.max_velocity_scaling_factor = 0.5
        goal.request.max_acceleration_scaling_factor = 0.5
        goal.request.start_state.is_diff = True
        c = Constraints()
        for name, angle in zip(ARM_JOINTS, q_goal):
            c.joint_constraints.append(JointConstraint(
                joint_name=name, position=float(angle),
                tolerance_above=0.005, tolerance_below=0.005, weight=1.0))
        goal.request.goal_constraints = [c]
        goal.planning_options.plan_only = True

        done = threading.Event()
        box = {}

        def got_result(fut):
            box['res'] = fut.result().result
            done.set()

        def got_goal(fut):
            handle = fut.result()
            if not handle.accepted:
                done.set()
                return
            handle.get_result_async().add_done_callback(got_result)

        self._moveit.send_goal_async(goal).add_done_callback(got_goal)
        if not done.wait(20.0) or 'res' not in box:
            raise RuntimeError('MoveIt returned no plan')
        res = box['res']
        if res.error_code.val != MoveItErrorCodes.SUCCESS:
            raise RuntimeError(f'MoveIt planning failed (code {res.error_code.val})')
        traj = res.planned_trajectory.joint_trajectory
        msg = JointTrajectory(joint_names=list(traj.joint_names), points=list(traj.points))
        end = msg.points[-1].time_from_start
        t = end.sec + end.nanosec * 1e-9
        self.get_logger().info(f'MoveIt plan: {len(msg.points)} points, {t:.2f} s')
        return msg, t

    def _move_arm(self, goal_handle, q_goal, target):
        if self._moveit is not None:
            msg, t = self._moveit_trajectory(q_goal)
        else:
            msg, t = self._direct_trajectory(q_goal)
        msg.header.stamp.sec = 0          # zero stamp = execute now
        msg.header.stamp.nanosec = 0
        self._arm_pub.publish(msg)

        tol = self._p('position_tolerance')
        t_end = time.monotonic() + t + self._p('move_timeout')
        while True:
            self._check_cancel(goal_handle)
            tip = self._tip()
            if tip is not None and math.dist(tip, target) <= tol:
                return
            if time.monotonic() > t_end:
                d = '?' if tip is None else distance_mm(tip, target)
                raise Aborted(f'arm did not reach the target ({d} mm away)')
            time.sleep(0.02)

    def _command_gripper(self, position):
        msg = JointTrajectory()
        msg.joint_names = [self._p('gripper_joint')]
        pt = JointTrajectoryPoint()
        pt.positions = [float(position)]
        pt.velocities = [0.0]
        pt.time_from_start = seconds_to_duration(self._p('gripper_time'))
        msg.points = [pt]
        self._grip_pub.publish(msg)

    def _actuate_gripper(self, goal_handle, position):
        self._command_gripper(position)
        name = self._p('gripper_joint')
        tol = self._p('gripper_tolerance')
        timeout = max(self._p('gripper_timeout'), self._p('gripper_time'))
        t0 = time.monotonic()
        while True:
            self._check_cancel(goal_handle)
            with self._lock:
                now = self._joints.get(name)
            elapsed = time.monotonic() - t0
            if now is None:
                # No gripper state (e.g. real servos only): wait the full time.
                if elapsed >= self._p('gripper_time') + 0.5:
                    return
            elif abs(now - position) <= tol:
                return
            elif elapsed > timeout:
                raise Aborted(f'gripper stuck at {now:.3f} (wanted {position:.3f})')
            time.sleep(0.02)


def main():
    rclpy.init()
    node = PickAndPlaceServer()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
