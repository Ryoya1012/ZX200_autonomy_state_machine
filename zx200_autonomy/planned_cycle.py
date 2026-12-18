"""Execute the GPT-authored joint trajectory for the Opera loading scene."""
import math
import time
from typing import NamedTuple

import rclpy
from com3_msgs.msg import JointCmd
from rclpy.node import Node
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState, PointCloud2
from sensor_msgs_py.point_cloud2 import read_points_numpy

from .dig_selection import best_cut, footprint_heights, removed_volume
from std_msgs.msg import Bool, Float64


JOINTS = ['swing_joint', 'boom_joint', 'arm_joint', 'bucket_joint']


class Segment(NamedTuple):
    name: str
    angles: tuple
    duration: float
    tolerance: float
    dwell: float


# Radians in JOINTS order. Durations and dwell are simulation seconds.
# The truck was measured 8.43 m behind the tracks, slightly off center.
PLAN = (
    Segment('approach', (0.00, -0.080, 0.87, -0.18), 2.1, .065, .35),
    Segment('penetrate', (0.00, 0.155, 0.91, 0.14), 2.4, .055, .50),
    Segment('scoop', (0.00, 0.145, 1.49, 1.13), 4.5, .070, .45),
    Segment('clear_ground', (0.00, -0.78, 1.80, 2.11), 4.8, .075, .50),
    Segment('align_with_bed', (3.113, -0.80, 1.84, 2.12), 10.8, .065, .45),
    Segment('extend_over_bed', (3.113, -0.53, 1.27, 2.26), 3.4, .060, .55),
    Segment('tip_bucket', (3.113, -0.50, 1.22, -0.46), 8.5, .070, 1.8),
    Segment('retract', (3.113, -1.08, 2.26, 1.98), 8.2, .080, .45),
    Segment('turn_home', (0.00, -1.08, 2.26, 1.98), 10.5, .075, .40),
    Segment('park', (0.00, -0.58, 1.88, 1.75), 3.4, .060, .80),
)


class PlannedArm(Node):
    def __init__(self, name='zx200_planned_cycle'):
        super().__init__(name)
        self.cmd = self.create_publisher(JointCmd, '/zx200/front_cmd', 10)
        self.end = self.create_publisher(Bool, '/end_dig', 10)
        self.create_subscription(Bool, '/start_dig', self.start, 10)
        self.create_subscription(JointState, '/zx200/joint_states', self.feedback, 10)
        self.create_subscription(Float64, '/ic120_0/soil_volume', self.soil, 10)
        self.create_subscription(PointCloud2, '/area_pc', self.terrain, 1)
        self.create_subscription(Odometry, '/zx200/global_pose', self.pose_update, qos_profile_sensor_data)
        self.points = self.pose = None
        self.terrain_at = self.pose_at = self.volume_at = -math.inf
        self.measured = None
        self.feedback_at = (-math.inf, -math.inf)
        self.volume = None
        self.departure_volume = None
        self.index = None
        self.origin = None
        self.previous = None
        self.create_timer(0.05, self.tick)

    def soil(self, msg):
        if math.isfinite(msg.data):
            self.volume = msg.data
            self.volume_at = self.get_clock().now().nanoseconds / 1e9

    def terrain(self, msg):
        if msg.header.frame_id.lstrip('/') != 'map':
            self.get_logger().warning(f'Ignoring /area_pc frame {msg.header.frame_id!r}; expected map',
                                      throttle_duration_sec=5)
        else:
            points = read_points_numpy(msg, field_names=['x', 'y', 'z'], skip_nans=True)
            self.points = points.reshape(-1, 3)
            self.terrain_at = msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9

    def pose_update(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = math.atan2(2*(q.w*q.z + q.x*q.y), 1-2*(q.y*q.y + q.z*q.z))
        if all(map(math.isfinite, (p.x, p.y, p.z, yaw))):
            self.pose = (p.x, p.y, p.z, yaw)
            self.pose_at = msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9

    def choose_cut(self):
        return best_cut(self.points, self.pose, self.efficiency)

    def yield_estimate(self, removed, gain):
        return gain if removed is None else .75 * removed + .25 * gain

    def select_pass(self, now):
        missing = []
        for topic, stamp, limit in (('/area_pc', self.terrain_at, 3),
                                    ('/zx200/global_pose', self.pose_at, 1),
                                    ('/ic120_0/soil_volume', self.volume_at, 1)):
            age = now - stamp
            if not math.isfinite(stamp):
                missing.append(f'{topic} 未受信')
            elif not -.1 <= age <= limit:
                missing.append(f'{topic} age={age:.2f}s')
        if missing:
            self.get_logger().info('入力待ち: ' + ', '.join(missing), throttle_duration_sec=5)
            return False
        self.cut = self.choose_cut()
        if self.cut is None:
            self.get_logger().warning('Waiting for terrain coverage across the digging area',
                                      throttle_duration_sec=5)
            return False
        self.cut_pose = self.pose
        self.before_cut = footprint_heights(self.points, self.cut_pose, self.cut)
        self.baseline = self.volume
        self.plan = self.make_plan()
        self.get_logger().info(f'Pass {self.completed + 1}/5: cut={self.cut}, truck={self.baseline}')
        return True

    def make_plan(self):
        plan = list(PLAN)
        for i in range(4):
            seg = PLAN[i]
            _, boom, arm, bucket = seg.angles
            pitch = self.cut.boom if i < 3 else 0.
            plan[i] = seg._replace(angles=(self.cut.yaw, boom + pitch, arm, bucket))
        return plan

    def feedback(self, msg):
        q = dict(zip(msg.name, msg.position))
        if all(n in q and math.isfinite(q[n]) for n in JOINTS):
            self.measured = tuple(q[n] for n in JOINTS)
            self.feedback_at = (self.get_clock().now().nanoseconds / 1e9, time.monotonic())

    def start(self, msg):
        if msg.data and self.index is None:
            self.index = 0
            self.origin = None
            self.previous = None
            self.completed = 0
            self.departure_volume = None
            self.plan = None
            # Material captured / estimated available. Update the selected pitch
            # from actual load gain; use a lower prior for untried pitch changes.
            self.efficiency = {0.: .30, .018: .24, -.018: .24}
            self.get_logger().info('Accepted /start_dig')

    def tick(self):
        if self.index is None:
            return
        now = self.get_clock().now().nanoseconds / 1e9
        if self.previous is not None and now < self.previous:
            self.get_logger().error('Simulation clock reset during loading; cycle cancelled')
            self.index = None
            return
        self.previous = now
        if (not 0 <= now - self.feedback_at[0] <= .6
                or time.monotonic() - self.feedback_at[1] > .6):
            self.origin = None
            return
        if self.plan is None and not self.select_pass(now):
            return
        s = self.plan[self.index]
        if self.origin is None:
            self.origin = self.measured
            self.began = now
            self.settled = None
            self.get_logger().info(f'{s.name} from={self.origin} target={s.angles} T={s.duration}')
        if not self.drive_segment(s, now):
            return
        if self.index == len(self.plan) - 1:
            if not (-.1 <= now - self.volume_at <= 1 and -.1 <= now - self.terrain_at <= 3):
                return
        self.advance(s, now)

    def start_transport(self):
        if self.completed == 4 and self.departure_volume is None:
            self.departure_volume = self.volume
            self.end.publish(Bool(data=True))
            self.get_logger().info('Published /end_dig at start of fifth return swing')

    def pass_gain(self):
        volume = self.volume if self.departure_volume is None else self.departure_volume
        return volume - self.baseline

    def drive_segment(self, s, now):
        self.last_target = s.angles
        elapsed = now - self.began
        u = min(1., elapsed / s.duration)
        blend = u*u*(3.-2.*u)
        q = [a + blend*(b-a) for a,b in zip(self.origin, s.angles)]
        self.cmd.publish(JointCmd(joint_name=JOINTS, control_type=0, position=q))
        if s.name == 'turn_home' and abs(q[0]-self.origin[0]) > 1e-9:
            self.start_transport()
        error = max(abs(a-b) for a,b in zip(self.measured,s.angles))
        if elapsed > s.duration + 15 and error > s.tolerance:
            self.get_logger().error(f'{s.name} timed out: measured={self.measured}, error={error}')
            self.index = None
            return False
        if u < 1. or error > s.tolerance:
            self.settled = None
            return False
        if self.settled is None:
            self.settled = now
        return now - self.settled >= s.dwell

    def advance(self, s, now):
        elapsed = now - self.began
        error = max(abs(a-b) for a,b in zip(self.measured, self.last_target))
        self.get_logger().info(f'{s.name} reached after {elapsed:.2f}s; error={error:.4f}; truck_volume={self.volume}')
        self.index += 1
        self.origin = None
        if self.index == len(self.plan):
            self.completed += 1
            gain = self.pass_gain()
            after = footprint_heights(self.points, self.cut_pose, self.cut)
            removed = removed_volume(self.before_cut, after)
            # Favor actual excavation. Load gain also rewards soil retained
            # through the lift and delivered to the truck.
            yield_estimate = self.yield_estimate(removed, gain)
            if self.cut.available > .01:
                observed = min(1., max(0., yield_estimate / self.cut.available))
                pitch = self.cut.boom
                self.efficiency[pitch] = (self.efficiency[pitch] + observed) / 2
            self.get_logger().info(f'Pass {self.completed}/5 complete; terrain_removed={removed}; delivered={gain:.4f}')
            self.plan = None
            if self.completed == 5:
                self.get_logger().info('ZX200 parked after five passes')
                self.index = None
            else:
                self.index = 0


def main(args=None):
    rclpy.init(args=args)
    node = PlannedArm()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
