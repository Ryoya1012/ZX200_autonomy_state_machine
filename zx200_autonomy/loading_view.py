"""Synchronize full 3-D machine poses for the loading guard and RViz."""
from copy import deepcopy
import time

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from message_filters import ApproximateTimeSynchronizer, Subscriber
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import JointState
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

from .loading_geometry import BUCKET, MARGIN, SLAB_LOW, SLAB_HIGH, Y, bucket_frame, clearance, joint, transform
from .planned_cycle import JOINTS


def base_pose(msg, frames):
    # Unity labels the excavator world pose "zx200/global_pose"; scene world->map is identity.
    if msg.header.frame_id.strip('/') not in frames:
        raise ValueError('unknown global pose frame')
    p, q = msg.pose.pose.position, msg.pose.pose.orientation
    return transform([p.x, p.y, p.z], Rotation.from_quat([q.x, q.y, q.z, q.w]))


class LoadingView:
    def __init__(self, node):
        self.node = node
        self.relative = None
        self.stamp = self.received = -float('inf')
        self.inputs = [Subscriber(node, kind, topic, qos_profile=qos_profile_sensor_data)
                       for kind, topic in [(Odometry, '/zx200/global_pose'),
                                           (Odometry, '/ic120_0/global_pose'),
                                           (JointState, '/zx200/joint_states'),
                                           (JointState, '/ic120_0/joint_states')]]
        self.sync = ApproximateTimeSynchronizer(self.inputs, 30, .06)
        self.sync.registerCallback(self.update)
        self.tf = TransformBroadcaster(node)
        self.markers = node.create_publisher(MarkerArray, '/loading/geometry', 1)

    def fresh(self, now):
        return (self.relative is not None and -.06 <= now-self.stamp <= .25
                and time.monotonic()-self.received <= .5)

    def update(self, zx, ic, arm, bed):
        try:
            machine = base_pose(zx, ('world', 'map', 'zx200/global_pose'))
            truck = base_pose(ic, ('world', 'map'))
            angles = dict(zip(arm.name, arm.position))
            q = [angles[k] for k in JOINTS]
            dump = dict(zip(bed.name, bed.position))
            if abs(dump['rotate_joint']) > .035:
                raise ValueError('rotated IC120 upper body outside calibrated model')
            vessel = truck @ joint((-3.0153, 0., .94605), Y, dump['dump_joint'])
            relative = np.linalg.inv(vessel) @ machine
            if not np.isfinite(relative).all() or not np.isfinite(q).all() or not np.isfinite(dump['rotate_joint']):
                raise ValueError('nonfinite loading geometry')
        except (KeyError, ValueError, np.linalg.LinAlgError) as exc:
            self.relative = None
            self.node.get_logger().warning(str(exc), throttle_duration_sec=5)
            return
        self.relative = relative
        self.stamp = min(m.header.stamp.sec + m.header.stamp.nanosec/1e9 for m in (zx, ic, arm, bed))
        self.received = time.monotonic()
        markers = []
        transforms = []
        gap = clearance(relative, q)
        for idx, (name, mat, box) in enumerate([
                ('bucket', machine @ bucket_frame(q), BUCKET), ('vessel', vessel, np.array([SLAB_LOW[0], SLAB_HIGH[0]]))]):
            tf = TransformStamped()
            tf.header.frame_id = 'map'
            tf.header.stamp = arm.header.stamp
            tf.child_frame_id = 'loading/'+name
            t = tf.transform.translation
            t.x, t.y, t.z = mat[:3, 3].tolist()
            r = tf.transform.rotation
            r.x, r.y, r.z, r.w = Rotation.from_matrix(mat[:3, :3]).as_quat().tolist()
            transforms.append(tf)
            m = Marker()
            m.header.frame_id = tf.child_frame_id
            m.header.stamp = tf.header.stamp
            m.ns, m.id, m.type = 'clearance', idx, Marker.CUBE
            m.pose.orientation.w = 1.
            m.pose.position.x, m.pose.position.y, m.pose.position.z = box.mean(axis=0).tolist()
            m.scale.x, m.scale.y, m.scale.z = (box[1]-box[0]).tolist()
            m.color.r, m.color.g, m.color.b = (1., .1, .1) if gap < MARGIN else (.1, .8, 1.-idx)
            m.color.a = .38
            m.lifetime.nanosec = 400000000
            markers.append(m)
            if name == 'vessel':
                for i in (1, 2):
                    slab = deepcopy(m)
                    slab.id = idx+i
                    low, high = SLAB_LOW[i], SLAB_HIGH[i]
                    slab.pose.position.x, slab.pose.position.y, slab.pose.position.z = ((low+high)/2).tolist()
                    slab.scale.x, slab.scale.y, slab.scale.z = (high-low).tolist()
                    markers.append(slab)
                mesh = Marker()
                mesh.header = m.header
                mesh.ns, mesh.id, mesh.type = 'mesh', 0, Marker.MESH_RESOURCE
                mesh.mesh_resource = 'package://ic120_description/meshes/ic120-vessel.dae'
                mesh.pose.orientation.w = 1.
                mesh.scale.x = mesh.scale.y = mesh.scale.z = 1.
                mesh.color.r = mesh.color.g = mesh.color.b = .75
                mesh.color.a = .8
                mesh.lifetime = m.lifetime
                markers.append(mesh)
        label = Marker()
        label.header = markers[0].header
        label.ns, label.id, label.type = 'distance', 0, Marker.TEXT_VIEW_FACING
        label.pose.orientation.w = 1.
        label.pose.position.z = 1.65
        label.scale.z = .22
        label.color.r = label.color.g = label.color.b = label.color.a = 1.
        label.text = f'Model clearance >= {gap:.2f} m'
        label.lifetime = markers[0].lifetime
        markers.append(label)
        self.tf.sendTransform(transforms)
        self.markers.publish(MarkerArray(markers=markers))


def main():
    rclpy.init()
    node = Node('loading_geometry_view')
    view = LoadingView(node)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
