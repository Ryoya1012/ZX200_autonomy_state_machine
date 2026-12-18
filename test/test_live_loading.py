"""Exercise five-pass loading through the ROS interfaces with a synthetic plant."""
import time

import numpy as np
import pytest
import rclpy
from com3_msgs.msg import JointCmd
from nav_msgs.msg import Odometry
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState, PointCloud2
from sensor_msgs_py.point_cloud2 import create_cloud_xyz32
from std_msgs.msg import Bool, Float64, Header

from zx200_autonomy.learned_cycle import LearnedArm
from zx200_autonomy.planned_cycle import JOINTS


@pytest.mark.parametrize('transfer_soil', [True, False], ids=['loaded', 'empty'])
def test_loading_job(transfer_soil):
    # ROS permits localhost participants to share a domain. Remap every topic
    # used here into a test namespace, including simulation time.
    names = ['/tf', '/loading/geometry', '/ic120_0/joint_states', '/clock', '/start_dig', '/end_dig', '/zx200/joint_states',
             '/zx200/front_cmd', '/zx200/global_pose', '/area_pc',
             '/ic120_0/global_pose', '/ic120_0/soil_volume', '/zx200/soil_volume',
             '/zx200/gpt/request']
    args = ['--ros-args', '-p', 'use_sim_time:=true']
    for name in names:
        args.extend(['-r', f'{name}:=/test_loading{name}'])
    rclpy.init(args=args)
    arm = LearnedArm()
    plant = Node('test_loading_plant')
    executor = SingleThreadedExecutor()
    executor.add_node(arm)
    executor.add_node(plant)
    pub = plant.create_publisher
    clock = pub(Clock, '/clock', 10)
    start = pub(Bool, '/start_dig', 10)
    feedback = pub(JointState, '/zx200/joint_states', 10)
    truck = pub(Odometry, '/ic120_0/global_pose', 10)
    bed_joints = pub(JointState, '/ic120_0/joint_states', 10)
    excavator = pub(Odometry, '/zx200/global_pose', 10)
    terrain = pub(PointCloud2, '/area_pc', 1)
    load = pub(Float64, '/ic120_0/soil_volume', 10)
    angles = [0., -.18, .85, -.14]
    command = angles.copy()
    observed_stages = set()
    ends = []
    passes = {}
    volume = 0.
    dump_times = []
    started = None

    plant.create_subscription(JointCmd, '/zx200/front_cmd',
                              lambda m: command.__setitem__(slice(None), m.position), 10)
    def on_handoff(msg):
        assert arm.completed == 4 and arm.plan[arm.index].name == 'return_arc'
        assert len(dump_times) == 5 and arm.swing_velocity != 0.
        ends.append(msg.data)

    plant.create_subscription(Bool, '/end_dig', on_handoff, 10)
    points = np.array([(x/5, y/5, 0.) for x in range(20, 49)
                       for y in range(-25, 26)], dtype=np.float32)
    cloud = create_cloud_xyz32(Header(frame_id='map'), points)
    try:
        limit = time.monotonic() + 5
        while not start.get_subscription_count():
            assert time.monotonic() < limit
            executor.spin_once(timeout_sec=.01)
        for tick in range(1, 9000):
            stamp = rclpy.time.Time(nanoseconds=tick*50_000_000).to_msg()
            clock.publish(Clock(clock=stamp))
            for i in range(4):
                angles[i] += np.clip(command[i]-angles[i], -.05, .05)
            feedback.publish(JointState(header=Header(stamp=stamp), name=JOINTS, position=angles))
            if tick % 4 == 0:
                pose = Odometry(header=Header(stamp=stamp, frame_id="world"))
                pose.pose.pose.orientation.w = 1.
                excavator.publish(pose)
                pose.pose.pose.position.x = -9.43 if ends else -8.43
                pose.pose.pose.position.z = -1.45
                pose.pose.pose.orientation.w = 0.
                pose.pose.pose.orientation.z = 1.
                truck.publish(pose)
                bed_joints.publish(JointState(header=Header(stamp=stamp), name=["rotate_joint", "dump_joint"], position=[0., 0.]))
                cloud.header.stamp = stamp
                terrain.publish(cloud)
            has_learned_stage = arm.index is not None and arm.plan
            if has_learned_stage:
                number, stage = arm.completed+1, arm.plan[arm.index].name
                observed_stages.add((number, stage))
                if stage == 'carry_arc' and number not in passes:
                    volume += .01  # Spill before opening must not confirm a dump.
                    passes[number] = False
                # Delay the first load update past the 60-second target.
                if (transfer_soil and stage == 'roll_out_soil' and angles[3] < 0
                        and not passes[number]
                        and (number != 1 or arm.now_s() - arm.dig_started >= 65.)):
                    volume += .4
                    passes[number] = True
            load.publish(Float64(data=volume))
            if tick == 10:
                start.publish(Bool(data=True))
            for _ in range(20):
                executor.spin_once(timeout_sec=.0001)
            if arm.dig_started is not None:
                started = arm.dig_started
            elif started is not None:
                elapsed = arm.now_s() - started
                if arm.index is None:
                    assert elapsed >= 75.
                else:
                    dump_times.append(elapsed)
                started = None
            if observed_stages and arm.index is None:
                for _ in range(10):
                    executor.spin_once(timeout_sec=.001)
                break
        if transfer_soil:
            assert len(dump_times) == 5 and all(0 < t <= 60. for t in dump_times[1:])
            assert 65. <= dump_times[0] <= 66.
            assert ends == [True] and arm.completed == 5
            assert passes == dict.fromkeys(range(1, 6), True)
            assert len(observed_stages) == 50
        else:
            assert (1, 'roll_out_soil') in observed_stages
            assert arm.index is None and not ends and arm.completed == 0
    finally:
        executor.shutdown()
        plant.destroy_node()
        arm.destroy_node()
        rclpy.shutdown()
