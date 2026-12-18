"""Closed-loop five-pass loading in the Opera simulation."""
import json
import math
import os

import numpy as np
from scipy.interpolate import PchipInterpolator
from com3_msgs.msg import JointCmd
from nav_msgs.msg import Odometry
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from std_msgs.msg import Float64, String

from .optimization import Estimate, maximize_throughput
from .dig_selection import cut_candidates
from .loading_geometry import BED_CENTER, CENTER_TOL, GUARDED, MARGIN, center_offset, guarded_step, motion_clear, fixed_pouring_profile, RELEASE_CURL, rim_height_gap
from .loading_view import LoadingView
from .planned_cycle import JOINTS, PlannedArm, Segment


DUMP_TARGET = 60.0
JOINT_MAX_SPEEDS = (.80, .80, .80, .80)  # swing, boom, arm, bucket in rad/s
MAX_SPEED = max(JOINT_MAX_SPEEDS)


def advance_swing(position, measured, target, velocity, dt, speed_limit, measured_rate=0.):
    # Keep the position servo from accumulating a large following error.
    # A proportional approach slows the setpoint before reaching its target.
    error = target - position
    direction = math.copysign(1., error)
    lead = direction * (position - measured)
    acceleration = .25
    tracking = min(JOINT_MAX_SPEEDS[0], max(0., direction*measured_rate))
    # Allow additional lead only while feedback is moving in the requested
    # direction and enough rotation remains for a controlled approach.
    lead_limit = .18 + min(1.65*tracking, .62, .45*abs(error))
    room = max(0., lead_limit-lead)
    brake_speed = math.sqrt((acceleration*dt)**2+2*acceleration*room)-acceleration*dt
    speed = min(JOINT_MAX_SPEEDS[0], speed_limit, 1.4*abs(error), 4.*room + tracking, brake_speed + tracking)
    desired = direction*speed
    velocity += max(-acceleration*dt, min(acceleration*dt, desired-velocity))
    return position + dt*velocity, velocity


def cruise_swing_limit(start, goal, position):
    """Limit endpoint speeds with a smooth transition to cruising speed."""
    # Blend only near the ends so the middle of a long swing can cruise.
    edge = min(abs(position-start), abs(goal-position))
    u = min(1., edge/.40)
    return .12 + (JOINT_MAX_SPEEDS[0]-.12)*u*u*(3.-2.*u)


def bed_approach_target(carry, center, measured_yaw):
    """Coordinate the final radian of swing with lowering and extending the arm."""
    remaining = abs(math.remainder(center[0]-measured_yaw, math.tau))
    progress = max(0., 1.-min(remaining, 1.))
    blend = progress*progress*(3.-2.*progress)
    return (center[0], *(a+blend*(b-a) for a,b in zip(carry[1:],center[1:])))


def bucket_opening_angle(start, end, elapsed):
    """Integrate a smoothstep velocity ramp, cruise and symmetric braking."""
    speed = JOINT_MAX_SPEEDS[3]
    travel = abs(end-start)
    ramp = min(.20, travel/speed)
    duration = travel/speed + ramp
    if elapsed >= duration or not ramp:
        return end
    t = max(0., elapsed)
    if t < ramp or t > duration-ramp:
        u = min(t, duration-t)/ramp
        distance = speed*ramp*u**3*(1.-.5*u)
        if t > duration-ramp:
            distance = travel-distance
    else:
        distance = speed*(t-.5*ramp)
    return start + math.copysign(distance, end-start)


class SwingCalibration:
    """Tune loaded and empty swing separately using displacement of the base."""
    def __init__(self):
        self.caps = {'carry_arc': .38, 'return_arc': .38}
        self.start = None

    def begin(self, pose):
        self.start = tuple(pose)
        self.travel = self.heading = 0.

    def limit(self, stage, pose):
        self.travel = max(self.travel, math.dist(pose[:2], self.start[:2]))
        self.heading = max(self.heading, abs(math.remainder(pose[3]-self.start[3], math.tau)))
        # The five-pass baseline stayed within 1.4 cm and 0.49 degrees.
        drift = max(self.travel/.015, self.heading/math.radians(.5))
        scale = SigmoidReference.weight((1.-drift)/.5)
        return .12 + (self.caps[stage]-.12)*scale

    def finish(self, stage):
        drift = max(self.travel/.015, self.heading/math.radians(.5))
        if drift < .65:
            self.caps[stage] = min(JOINT_MAX_SPEEDS[0], self.caps[stage]+.05)
        elif drift >= 1.:
            self.caps[stage] = max(.20, self.caps[stage]-.08)


class SigmoidReference:
    """Blend each incremental target change over 0.5 s, retaining unfinished moves."""
    duration = .50

    def __init__(self, position):
        self.position = np.array(position, dtype=float)
        self.goal = self.position.copy()
        self.elapsed = 0.
        self.pending = []

    @staticmethod
    def weight(u):
        # Logistic of 3*logit(u), with zero slope and curvature at both ends.
        u = min(1., max(0., u))
        return u**3 / (u**3 + (1.-u)**3)

    def update(self, target, speed, dt):
        if dt <= 0:
            return self.position.tolist()
        limit = dt*np.minimum(JOINT_MAX_SPEEDS, speed)
        change = np.clip(np.asarray(target)-self.goal, -limit, limit)
        self.goal += change
        if np.any(change):
            self.pending.append((self.elapsed, change))
        end = self.elapsed + dt
        remaining = []
        for start, delta in self.pending:
            before = (self.elapsed-start)/self.duration
            after = (end-start)/self.duration
            self.position += (self.weight(after)-self.weight(before))*delta
            if after < 1.:
                remaining.append((start, delta))
        self.pending = remaining
        self.elapsed = end
        return self.position.tolist()


class CuttingCurve:
    """A continuous four-joint path from approach through the end of the cut."""
    def __init__(self, start, stages, moves, direct_guides=False):
        poses = [np.asarray(start, dtype=float)]
        knots = [0.]
        self.ends = []
        for stage in stages:
            end = np.asarray(stage.angles)
            # The learned offset bends the path between successive cut anchors.
            guide = (poses[-1]+end)/2 + .35*(np.asarray(moves[stage.name])-end)
            if direct_guides:
                guide = np.asarray(moves[stage.name])
            points = (end,) if np.allclose(guide, end) or np.allclose(guide, poses[-1]) else (guide, end)
            for pose in points:
                duration = np.max(np.abs(pose-poses[-1])/JOINT_MAX_SPEEDS)
                knots.append(knots[-1]+max(.10, duration))
                poses.append(pose)
            self.ends.append(knots[-1])
        self.curve = PchipInterpolator(knots, poses, axis=0)
        self.phase = 0.

    def step(self, measured, dt):
        # A lagging machine slows progress along the curve as a whole.
        error = max(abs(self.curve(self.phase)-measured))
        scale = SigmoidReference.weight((.35-error)/.20)
        self.phase = min(self.ends[-1], self.phase + dt*scale)
        return self.curve(self.phase).tolist()


class LiveArm(PlannedArm):
    def __init__(self, decision_source=None):
        super().__init__('zx200_live_gpt')
        self.swing_calibration = SwingCalibration()
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.requests = self.create_publisher(String, '/zx200/gpt/request', qos)
        self.create_subscription(Odometry, '/ic120_0/global_pose', self.truck_cb, qos_profile_sensor_data)
        self.create_subscription(Float64, '/zx200/soil_volume', self.bucket_cb, qos_profile_sensor_data)
        self.geometry = LoadingView(self)
        self.truck = self.bucket = None
        self.truck_at = self.bucket_at = -math.inf
        self.active = self.stage = None
        self.move_sent = False
        self.swing_velocity = self.measured_swing_rate = 0.
        self.swing_sample = None
        self.dig_started = None
        self.recovery = json.loads(os.environ.get('ZX200_CONFIRMED_DUMP', 'null'))
        self.recovering = False
        self.fixed_cycle_seconds = 45.
        self.get_logger().info(decision_source)

    def now_s(self):
        return self.get_clock().now().nanoseconds / 1e9

    def feedback(self, msg):
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9
        if -.1 <= self.now_s() - stamp <= .6:
            super().feedback(msg)
            if self.measured is not None:
                if self.swing_sample is not None:
                    old_stamp, old_angle = self.swing_sample
                    dt = stamp-old_stamp
                    if .001 <= dt <= .25:
                        rate = math.remainder(self.measured[0]-old_angle, math.tau)/dt
                        self.measured_swing_rate += (1-math.exp(-dt/.18))*(rate-self.measured_swing_rate)
                    elif dt > .25 or dt < 0:
                        self.measured_swing_rate = 0.
                self.swing_sample = stamp, self.measured[0]
            # Unity reports swing in [-pi, pi]. Track it on the same branch as
            # the running position command, including when crossing +pi.
            reference = getattr(self, 'command', None)
            if self.index is not None and reference is not None and self.measured is not None:
                yaw = reference[0] + math.remainder(self.measured[0] - reference[0], math.tau)
                self.measured = (yaw, *self.measured[1:])

    def truck_cb(self, msg):
        p = msg.pose.pose.position
        if all(map(math.isfinite, (p.x, p.y, p.z))):
            self.truck = [p.x, p.y, p.z]
            self.truck_at = msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9

    def bucket_cb(self, msg):
        if math.isfinite(msg.data):
            self.bucket = msg.data
            self.bucket_at = self.now_s()

    def select_pass(self, now):
        if self.truck is None or not -.1 <= now - self.truck_at <= 1:
            return False
        if not self.geometry.fresh(now):
            self.get_logger().info('Waiting for synchronized bucket and vessel poses', throttle_duration_sec=3)
            return False
        if self.recovery is not None:
            if self.volume is None or now-self.volume_at > 1 or self.pose is None or now-self.pose_at > 1:
                return False
            record = self.recovery
            self.recovery = None
            yaw, boom, arm, curl = self.measured
            if record.get('parked'):
                for name, cap in record.get('swing_caps', {}).items():
                    if name in self.swing_calibration.caps and .20 <= cap <= JOINT_MAX_SPEEDS[0]:
                        self.swing_calibration.caps[name] = cap
                park = (0., -.18, .85, -.14)
                expected = record.get("dig_side_pose", park)
                if (not 1 <= record['count'] <= 4 or abs(self.volume-record['volume']) > .01
                        or max(abs(a-b) for a,b in zip(self.measured, expected)) > .15):
                    self.index = None
                    self.get_logger().error('Scene no longer matches completed pass; job stopped')
                    return False
                self.completed = record['count']
                self.efficiency.update({float(k): v for k,v in record['efficiency'].items()})
                if 'dig_side_pose' in record:
                    if abs(yaw) > .6 or not motion_clear(self.geometry.relative, self.measured, park):
                        self.index = None
                        self.get_logger().error('Return to park unavailable; job stopped')
                        return False
                    self.start_heading = self.pose[3]
                    self.recovering = True
                    self.plan = [Segment('park', park, 2.2, .07, .20)]
                    return True
                self.get_logger().info(f'Resuming at park with {self.completed} confirmed passes')
                return False
            if record.get('folded'):
                expected = record['joints']
                if (not 1 <= record['count'] <= 4 or abs(self.volume-record['volume']) > .01
                        or max(abs(a-b) for a,b in zip(self.measured,expected)) > .12):
                    self.index = None
                    self.get_logger().error('Folded recovery pose or payload changed; job stopped')
                    return False
                self.completed = record['count']
                self.efficiency.update({float(k): v for k,v in record['efficiency'].items()})
                self.recovering = True
                self.start_heading = self.pose[3]
                self.plan = [Segment('return_arc', (0., boom, arm, curl), 4., .075, .15),
                             Segment('park', (0., -.18, .85, -.14), 2.2, .07, .2)]
                return True
            if (not 1 <= record['count'] <= 4 or abs(self.volume-record['volume']) > .01
                    or abs(math.remainder(yaw-record['yaw'], math.tau)) > .10
                    or max(abs(boom-record['boom']), abs(arm-record.get('arm', 1.20)), abs(curl+.47)) > .15):
                self.index = None
                self.get_logger().error('Scene no longer matches confirmed dump; job stopped')
                return False
            self.completed = record['count']
            self.recovering = True
            self.start_heading = self.pose[3]
            self.plan = [
                Segment('retract', (yaw, -1.05, 2.16, 1.90), 3.5, .075, .15),
                Segment('return_arc', (0., -1.05, 2.16, 1.90), 4., .075, .15),
                Segment('park', (0., -.18, .85, -.14), 2.2, .07, .2),
            ]
            self.get_logger().info(f'Resuming after {self.completed} confirmed dumps, load={self.volume:.4f}')
            return True
        selected = super().select_pass(now)
        if selected and self.pour_path is None:
            self.plan = None
            self.get_logger().error('No pouring arc with modeled clearance; job stopped')
            self.index = None
            return False
        if selected:
            self.active = None
            self.dig_started = None
            self.dump_baseline = None
            self.overrun_progress = None
            self.start_heading = self.pose[3]
            self.cut_curve = None
            self.request_pass_moves()
        return selected

    def apply_pass_move(self, s, now):
        if self.departure_volume is None and math.dist(self.truck[:2], self.pass_truck[:2]) > .5:
            self.get_logger().error('Truck left planned loading position; job stopped')
            self.index = None
            return False
        intermediate = self.pass_moves[s.name]
        if not self.move_sent:
            self.move_start = now
            self.active = dict(action='move', target=intermediate, speed=MAX_SPEED)
        elif self.active is None or self.active['action'] == 'move':
            error = max(abs(a-b) for a,b in zip(intermediate, self.measured))
            if self.active is None or error <= s.tolerance or now-self.move_start >= .85:
                self.active = dict(action='finish', target=s.angles, speed=MAX_SPEED)
        return True

    def yield_estimate(self, removed, gain):
        return max(0., gain)

    def choose_cut(self):
        center = np.linalg.solve(self.geometry.relative, [*BED_CENTER, 1.18, 1.])
        bed = math.atan2(center[1], center[0]) % math.tau
        side = 1 if self.completed % 2 == 0 else -1

        def evaluate(cut):
            # Total swing to the cut, loaded swing, empty return, then park.
            yaw = cut.yaw
            travel = (abs(yaw + side*.06 - self.measured[0]) + abs(bed-.10-(yaw+.20))
                      + abs(bed-(yaw+.12)) + abs(yaw+.12))
            # Initial cycle model from the preceding Unity trials, including
            # planning and the non-swing parts of excavation and recovery.
            return Estimate(cut.score, self.fixed_cycle_seconds + travel / .17)

        result = maximize_throughput(cut_candidates(self.points, self.pose, self.efficiency), evaluate)
        if result is None:
            return None
        cut, estimate = result
        self.predicted_time = estimate.seconds
        self.cycle_start = self.now_s()
        self.get_logger().info(f'Chosen cut: {estimate.gain:.3f} m3 / {estimate.seconds:.1f} s'
                               f' = {estimate.per_minute:.3f} m3/min predicted')
        return cut

    def make_plan(self):
        yaw, pitch = self.cut.yaw, self.cut.boom
        # Mid-opening target in vessel-pin coordinates, expressed in the ZX200 base.
        center = np.linalg.solve(self.geometry.relative, [*BED_CENTER, 1.18, 1.])
        bed = math.atan2(center[1], center[0]) % math.tau
        side = 1 if self.completed % 2 == 0 else -1
        # Plan a continuous side-entry cut, lift-and-turn, then a pouring arc.
        # The learned policy interpolates intermediate motions between anchors.
        # Keep the loaded bucket pitch by moving 0.30 rad of curl into
        # the arm during lifting and carrying; opening starts above the bed.
        carry_curl = 1.74
        plan = [
            Segment('approach', (yaw + side*.06, -.07, .92, -.16), 0.95, .11, .05),
            Segment('diagonal_entry', (yaw + side*.025, .15+pitch, .95, .13), 0.75, .085, .06),
            Segment('pull_across_cut', (yaw, .14+pitch, 1.47, 1.11), 1.05, .125, .08),
            Segment('curl_while_lifting', (yaw+.20, -.75, 2.13, carry_curl), 1.25, .11, .07),
            Segment('carry_arc', (bed-.10, -.67, 1.79, carry_curl), 2.45, .12, .05),
            Segment('center_above_bed', (bed, -.53, 1.71, carry_curl), 0.8, .065, .08),
            Segment('roll_out_soil', (bed, -.50, 1.65, -.47), 2.05, .07, .45),
            Segment('retract', (bed-.08, -1.02, 2.16, 1.90), 3.5, .075, .15),
            Segment('return_arc', (yaw+.12, -.86, 2.00, 1.80), 4.0, .075, .15),
            Segment('park', (0., -.18, .85, -.14) if self.completed < 4 else
                    (0., -.57, 1.89, 1.73), 2.2, .07, .20),
        ]

        center, dump = plan[5:7]
        self.pour_path = fixed_pouring_profile(self.geometry.relative, center.angles, dump.angles)
        if self.pour_path is not None:
            for i in (3, 4):
                yaw, _, arm, bucket = plan[i].angles
                plan[i] = plan[i]._replace(angles=(yaw, -.91, arm, bucket))
            plan[5] = center._replace(angles=tuple(self.pour_path[0]))
            plan[6] = dump._replace(angles=tuple(self.pour_path[-1]))
        return plan

    def hold(self):
        self.swing_velocity = 0.
        if not self.holding:
            self.command = list(self.measured)
        self.holding = True
        self.cmd.publish(JointCmd(joint_name=JOINTS, control_type=0, position=self.command))
        self.settled = None
        return False

    def start(self, msg):
        if msg.data and self.index is None:
            self.dig_started = self.active = None
        super().start(msg)

    def tick(self):
        now = self.now_s()
        if (self.index is not None and self.dig_started is not None
                and now - self.dig_started > DUMP_TARGET):
            if self.overrun_progress is None:
                self.get_logger().info('60 s target exceeded; continuing while the operation progresses')
            prior = self.overrun_progress
            if (prior is None or self.index != prior[1]
                    or max(abs(a-b) for a,b in zip(self.measured, prior[2])) > .025
                    or self.volume > prior[3] + .0001):
                self.overrun_progress = (now, self.index, tuple(self.measured), self.volume)
            elif now-prior[0] >= 15.:
                self.hold()
                self.get_logger().error('No progress for 15 s beyond dump target; job stopped')
                self.index = self.active = self.dig_started = None
                return
        if (self.index is not None and self.plan and self.plan[self.index].name in GUARDED
                and self.origin is not None and not self.geometry.fresh(now)):
            self.get_logger().warning('Holding for synchronized loading poses', throttle_duration_sec=2)
            self.hold()
            return
        super().tick()

    def drive_segment(self, s, now):
        stage = (self.completed, s.name, self.began)
        if stage != self.stage:
            self.stage = stage
            self.move_sent = False
            self.active = None
            previous = getattr(self, 'command', None)
            swing = previous[0] if previous is not None and self.index != 0 else self.measured[0]
            if s.name != 'center_above_bed':
                self.swing_start = swing
            if s.name in self.swing_calibration.caps and getattr(self, 'calibration_stage', None) != (self.completed, s.name):
                self.calibration_stage = (self.completed, s.name)
                self.swing_calibration.begin(self.pose)
            if previous is None or self.index == 0 or self.holding:
                self.command = list(self.measured)
                self.blend = SigmoidReference(self.command)
            if self.index == 0:
                self.swing_velocity = 0.
            self.holding = False
            self.last_control = now
            if s.name == 'roll_out_soil':
                self.pour_axes = tuple(self.command[:3])
                self.pour_start = self.command[3]
                self.pour_elapsed = 0.
                self.last_load_change = now
                self.stable_load = self.volume
            if s.name == 'retract':
                self.retract_origin = self.measured
        dt = max(0., min(.1, now-self.last_control))
        self.last_control = now
        if not (-.1 <= now-self.terrain_at <= 3 and -.1 <= now-self.pose_at <= 1
                and -.1 <= now-self.volume_at <= 1 and -.1 <= now-self.truck_at <= 1):
            self.active = None
            return self.hold()
        if self.recovering:
            target, speed, can_finish = s.angles, MAX_SPEED, True
        else:
            if not self.apply_pass_move(s, now):
                return self.hold()
            target, speed = self.active['target'], self.active['speed']
            can_finish = self.active['action'] == 'finish'
        if self.index == 0 and not self.recovering and self.dig_started is None:
            self.dig_started = now
        if s.name == 'roll_out_soil' and self.dump_baseline is None:
            self.dump_baseline = self.volume
        if self.holding:
            self.command = list(self.measured)
            self.blend = SigmoidReference(self.command)
        self.holding = False
        continuous_cut = (not self.recovering
                          and s.name in ('approach', 'diagonal_entry', 'pull_across_cut'))
        if continuous_cut:
            if self.cut_curve is None:
                self.cut_curve = CuttingCurve(self.measured, self.plan[:3], self.pass_moves, direct_guides=True)
            target = self.cut_curve.step(self.measured, dt)
            can_finish = self.cut_curve.phase >= self.cut_curve.ends[self.index]
        if s.name == 'center_above_bed':
            # A small base displacement during digging changes the vessel-relative yaw.
            # Re-anchor both endpoints before opening if the planned center has shifted.
            if np.linalg.norm(center_offset(self.geometry.relative, (*s.angles[:3], RELEASE_CURL))) > .045:
                dump = self.plan[self.index+1]
                path = fixed_pouring_profile(self.geometry.relative, s.angles, dump.angles)
                if path is None:
                    self.get_logger().error('No centered release path at current poses; job stopped')
                    self.index = None
                    return self.hold()
                self.pour_path = path
                s = self.plan[self.index] = s._replace(angles=tuple(path[0]))
                self.plan[self.index+1] = dump._replace(angles=tuple(path[-1]))
            can_finish = (can_finish and abs(self.measured[1]-s.angles[1]) < .012
                          and np.linalg.norm(center_offset(self.geometry.relative, (*self.measured[:3], RELEASE_CURL))) <= CENTER_TOL)
        if s.name in ('carry_arc', 'center_above_bed'):
            center_index = self.index+1 if s.name == 'carry_arc' else self.index
            center = self.plan[center_index].angles
            carry = self.plan[center_index-1].angles
            target = bed_approach_target(carry, center, self.measured[0])
        if s.name == 'roll_out_soil':
            speed = JOINT_MAX_SPEEDS[3]
            curl = self.measured[3]
            self.pour_elapsed += dt
            target = (*self.pour_axes, bucket_opening_angle(self.pour_start, s.angles[3], self.pour_elapsed))
            offset = np.linalg.norm(center_offset(self.geometry.relative, (*self.measured[:3], RELEASE_CURL)))
            if offset > CENTER_TOL:
                self.get_logger().error('Fixed discharge aim moved outside center tolerance; job stopped')
                self.index = None
                return self.hold()
            if abs(self.volume-self.stable_load) >= .001:
                self.stable_load = self.volume
                self.last_load_change = now
            # Recent loaded passes finished releasing by 0.62 rad. Require a
            # deeper opening, a settled load signal and substantial delivery.
            gain = self.volume-max(self.dump_baseline, self.baseline)
            bulk_complete = curl <= .55 and gain >= .40
            fully_open = abs(curl-s.angles[3]) < .025 and abs(self.measured[1]-s.angles[1]) < .012
            dump_complete = (can_finish and gain > 1e-4 and (bulk_complete or fully_open)
                             and offset <= CENTER_TOL and self.volume_at-self.last_load_change >= s.dwell)
        if s.name == 'retract':
            yaw, _, arm, curl = self.retract_origin
            # Blend curling into the lift and folding into the curl. Each
            # simultaneous joint command still passes the swept-volume guard.
            raised = SigmoidReference.weight((-.70-self.measured[1])/.30)
            folded = SigmoidReference.weight((self.measured[3]-.55)/1.10)
            target = (yaw, -1.05, arm+folded*(2.16-arm), curl+raised*(1.90-curl))
            can_finish = can_finish and raised >= .999 and folded >= .999
        if s.name == 'return_arc':
            target = (target[0], *self.origin[1:])
        swing_speed = speed
        smooth_arc = s.name in ('carry_arc', 'center_above_bed', 'return_arc')
        if smooth_arc:
            # Keep one yaw endpoint through the intermediate/finish handover.
            key = 'return_arc' if s.name == 'return_arc' else 'carry_arc'
            if key == 'return_arc':
                target = (s.angles[0], *target[1:])
            swing_speed = min(speed, self.swing_calibration.limit(key, self.pose), cruise_swing_limit(self.swing_start, target[0], self.command[0]))
        candidate = list(target) if s.name == 'roll_out_soil' else self.blend.update(target, speed, dt)
        candidate[0], next_velocity = advance_swing(
            self.command[0], self.measured[0], candidate[0], self.swing_velocity, dt, swing_speed, self.measured_swing_rate)
        if abs(math.remainder(self.pose[3]-self.start_heading, math.tau)) > math.radians(3):
            self.get_logger().error('ZX200 base yaw drift exceeded 3 degrees; job stopped')
            self.index = None
            return self.hold()
        limit = dt*np.minimum(JOINT_MAX_SPEEDS, speed)
        if s.name == 'roll_out_soil':
            limit[:3] = 0.
            candidate[:3] = self.pour_axes
        previous = np.asarray(self.command)
        if s.name in GUARDED or (self.recovering and s.name == 'park'):
            if not self.geometry.fresh(now):
                self.get_logger().warning('Holding for fresh loading geometry', throttle_duration_sec=2)
                return self.hold()
            limited = guarded_step(self.geometry.relative, self.measured, previous, candidate, limit)
            if limited is None:
                self.get_logger().error('No speed-limited command with sufficient clearance; job stopped')
                self.index = None
                return self.hold()
        else:
            limited = np.clip(candidate, previous-limit, previous+limit)
        if dt > 0:
            next_velocity = (limited[0]-previous[0])/dt
        candidate = limited.tolist()
        if not np.allclose(self.blend.position[1:], candidate[1:], rtol=0., atol=1e-9):
            self.blend = SigmoidReference(candidate)
        self.swing_velocity = next_velocity
        self.command = candidate
        self.cmd.publish(JointCmd(joint_name=JOINTS, control_type=0, position=self.command))
        if s.name == 'return_arc' and (candidate[0]-previous[0])*(s.angles[0]-previous[0]) > 0:
            self.start_transport()
        if not self.move_sent and self.active and self.active['action'] == 'move':
            self.move_sent = True
        self.last_target = target
        if s.name == 'roll_out_soil':
            return dump_complete
        if s.name == 'carry_arc':
            # Pass this marker in motion with the same endpoint in the next stage.
            return can_finish and abs(target[0]-self.measured[0]) <= .35
        if continuous_cut and self.index < 2:
            # These stage boundaries are markers on one path, not stop points.
            return can_finish
        if (not can_finish or (smooth_arc and abs(next_velocity) > .035)
                or max(abs(a-b) for a,b in zip(self.measured,target)) > s.tolerance):
            self.settled = None
            return False
        if self.settled is None:
            self.settled = now
        return now-self.settled >= s.dwell

    def advance(self, s, now):
        if s.name in ('center_above_bed', 'return_arc'):
            key = 'carry_arc' if s.name == 'center_above_bed' else s.name
            used = self.swing_calibration.caps[key]
            self.swing_calibration.finish(key)
            self.get_logger().info(f'{key}: cap={used:.2f} rad/s; base travel='
                                   f'{self.swing_calibration.travel:.4f} m; heading='
                                   f'{math.degrees(self.swing_calibration.heading):.3f} deg; '
                                   f'next cap={self.swing_calibration.caps[key]:.2f} rad/s')
        if self.recovering:
            self.index += 1
            self.origin = None
            if self.index == len(self.plan):
                self.get_logger().info('Recovery complete; starting next excavation')
                self.plan = None
                self.index = 0
                self.recovering = False
            return
        if s.name == 'roll_out_soil':
            gap = rim_height_gap(self.geometry.relative, self.measured)
            if gap is not None:
                self.get_logger().info(f'Bucket height above local vessel rim at release: {gap:.3f} m')
            self.get_logger().info(f'Pass {self.completed+1}/5 dump confirmed: '
                                   f'{now-self.dig_started:.2f}s; truck gain={self.volume-self.baseline:.4f}')
            self.dig_started = None
        self.active = None
        if self.index == len(self.plan)-1:
            duration = max(.001, now-self.cycle_start)
            gain = self.pass_gain()
            self.get_logger().info(f'Cycle throughput {60*gain/duration:.3f} m3/min; '
                                   f'{gain:.4f} m3 in {duration:.2f} s including return')
            self.fixed_cycle_seconds = max(1., self.fixed_cycle_seconds + .5*(duration-self.predicted_time))
        super().advance(s, now)
        if self.index is None:
            self.requests.publish(String(data=json.dumps({'status':'complete','passes':5})))
