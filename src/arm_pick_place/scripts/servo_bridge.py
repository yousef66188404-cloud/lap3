#!/usr/bin/env python3
"""Serial bridge: ROS joint trajectories -> ESP32 hobby servos (Lab 2 bridge).

Listens to the same topics the Gazebo controllers use, so the real arm
follows exactly what the simulation is told:

  /arm_controller/joint_trajectory      joint1..joint4  (rad, +-pi/2)
  /gripper_controller/joint_trajectory  gripper_joint   (rad, 0 closed .. 0.6 open)

Every trajectory point becomes one ASCII line sent when that point starts:

  A,<s1>,<s2>,<s3>,<s4>,<ms>\n   arm servos in degrees (90 = joint zero)
  G,<sg>,<ms>\n                  gripper servo in degrees

<ms> is how long the ESP32 should take to reach the angles (it interpolates).
"""
import math
import time
from collections import deque

import rclpy
from rclpy.node import Node
from trajectory_msgs.msg import JointTrajectory

ARM_JOINTS = ('joint1', 'joint2', 'joint3', 'joint4')


def rad_to_servo(angle):
    angle = max(-math.pi / 2, min(math.pi / 2, angle))
    return int(round(90 + math.degrees(angle)))


def to_ms(duration):
    return duration.sec * 1000 + int(round(duration.nanosec / 1e6))


class ServoBridge(Node):

    def __init__(self):
        super().__init__('servo_bridge')
        self.declare_parameter('port', '/dev/ttyUSB0')
        self.declare_parameter('baud', 115200)
        self.declare_parameter('gripper_open_rad', 0.6)
        self.declare_parameter('gripper_open_deg', 90)
        self.declare_parameter('gripper_closed_deg', 20)
        self.serial = None
        self.ready_at = 0.0
        self.retry_at = 0.0
        self.queue = deque()           # (send_time, bytes)
        self.create_subscription(JointTrajectory, '/arm_controller/joint_trajectory',
                                 self.on_arm, 10)
        self.create_subscription(JointTrajectory, '/gripper_controller/joint_trajectory',
                                 self.on_gripper, 10)
        self.create_timer(0.01, self.tick)

    # ------------------------------------------------------------ encoding
    def schedule(self, lines):
        start = time.monotonic()
        # a new trajectory replaces whatever was still queued
        self.queue = deque((start + t, line.encode('ascii')) for t, line in lines)
        self.tick()

    def on_arm(self, msg):
        try:
            idx = [msg.joint_names.index(j) for j in ARM_JOINTS]
        except ValueError:
            self.get_logger().warn('arm trajectory must contain joint1..joint4')
            return
        lines, prev = [], 0
        for pt in msg.points:
            end = to_ms(pt.time_from_start)
            servo = [rad_to_servo(pt.positions[i]) for i in idx]
            lines.append((prev / 1000.0, 'A,%d,%d,%d,%d,%d\n' % (*servo, max(0, end - prev))))
            prev = end
        self.schedule(lines)

    def on_gripper(self, msg):
        if 'gripper_joint' not in msg.joint_names or not msg.points:
            return
        i = msg.joint_names.index('gripper_joint')
        pt = msg.points[-1]
        frac = max(0.0, min(1.0, pt.positions[i] / self.get_parameter('gripper_open_rad').value))
        lo = self.get_parameter('gripper_closed_deg').value
        hi = self.get_parameter('gripper_open_deg').value
        deg = int(round(lo + frac * (hi - lo)))
        line = 'G,%d,%d\n' % (deg, to_ms(pt.time_from_start))
        self.queue.append((time.monotonic(), line.encode('ascii')))
        self.tick()

    # ------------------------------------------------------------ serial I/O
    def tick(self):
        now = time.monotonic()
        if self.serial is None:
            if now >= self.retry_at:
                self.retry_at = now + 2.0
                self.open_port()
            return
        if now < self.ready_at:
            return
        try:
            while self.serial.in_waiting:
                text = self.serial.readline().decode('ascii', 'replace').strip()
                if text:
                    self.get_logger().info(f'ESP32: {text}')
            while self.queue and now >= self.queue[0][0]:
                _, data = self.queue.popleft()
                self.serial.write(data)
                self.get_logger().debug(data.decode().strip())
        except Exception as err:            # unplugged cable etc.
            self.get_logger().error(f'serial error: {err}')
            self.serial.close()
            self.serial = None

    def open_port(self):
        import serial
        port = self.get_parameter('port').value
        try:
            self.serial = serial.Serial(port, self.get_parameter('baud').value,
                                        timeout=0, write_timeout=0.1)
        except serial.SerialException as err:
            self.get_logger().warn(f'cannot open {port}: {err} (retrying)')
            return
        self.ready_at = time.monotonic() + 2.5      # ESP32 resets on connect
        self.get_logger().info(f'connected to {port}')


def main():
    rclpy.init()
    node = ServoBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node.serial is not None:
            node.serial.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
