"""Loading geometry in ROS FLU metres for the OperaSim-PhysX machines."""
import itertools
import math

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares

# Outward-rounded local extents of zx200-bucket.dae and ic120-vessel.dae.
# Treat the whole vessel as solid: the bucket must pour from above the opening.
BUCKET = np.array([[-.401, -.569, -.100], [1.258, .558, 1.166]])
VESSEL = np.array([[-.583, -1.283, -.087], [3.740, 1.317, 1.926]])
CORNERS = np.array(list(itertools.product(*BUCKET.T)))
MARGIN = .25
POUR_GAP = .50
# Upper surface from ic120-vessel.dae triangles clipped to x slabs (mm rounded
# outwards). Each solid slab covers the full width, including the open bed.
RIM_X = np.array([-.583, 3., 3.25, 3.740])
RIM_TOP = np.array([1.183, 1.466, 1.926])
# Upper bounds on radius from each joint to any bucket point, in metres.
REACH = np.array([11., 10.6, 4.8, 1.9])
SLAB_LOW = np.column_stack((RIM_X[:-1], np.full(3, VESSEL[0, 1]), np.full(3, VESSEL[0, 2])))
SLAB_HIGH = np.column_stack((RIM_X[1:], np.full(3, VESSEL[1, 1]), RIM_TOP))
GUARDED = {'carry_arc', 'center_above_bed', 'roll_out_soil', 'retract', 'return_arc'}


def transform(xyz, rotation):
    m = np.eye(4)
    m[:3, :3] = rotation.as_matrix()
    m[:3, 3] = xyz
    return m


def joint(xyz, axis, angle):
    return transform(xyz, Rotation.from_rotvec(np.array(axis) * angle))


Y = (0, 1, 0)
Z = (0, 0, 1)


def bucket_frame(q):
    # Origins/axes from Assets/Machines/zx200/zx200.urdf, including fixed RPY.
    swing, boom, arm, bucket = q
    return (joint((.10787, -.034301, 1.1206), Z, swing)
            @ joint((.22767, -.040187, .83669), Y, boom + math.radians(35))
            @ joint((4.7878, .010957, 2.9959), Y, arm + math.radians(15))
            @ joint((1.8954, -.023546, 2.1809), Y, bucket - math.radians(20)))


def clearance(vessel_from_machine, q):
    m = vessel_from_machine @ bucket_frame(q)
    corners = CORNERS @ m[:3, :3].T + m[:3, 3]
    gap = np.maximum(SLAB_LOW - corners.max(axis=0), corners.min(axis=0) - SLAB_HIGH)
    return float(np.linalg.norm(np.maximum(gap, 0.), axis=1).min())


def swept_bound(relative, start, end):
    # Any combination of independently tracking joints between these endpoints
    # lies within this Cartesian radius of the midpoint configuration.
    a, b = np.asarray(start), np.asarray(end)
    return clearance(relative, (a+b)/2) - REACH @ np.abs(b-a)/2


def motion_clear(relative, start, end, depth=0):
    bound = swept_bound(relative, start, end)
    if bound >= MARGIN:
        return True
    a, b = np.asarray(start), np.asarray(end)
    mid = (a+b)/2
    if depth >= 7 or clearance(relative, mid) < MARGIN:
        return False
    # Independent joint tracking forms a box, not a line. Split one axis at a
    # time so both child boxes together still cover every possible joint pose.
    k = np.argmax(REACH * np.abs(b-a))
    left, right = b.copy(), a.copy()
    left[k] = right[k] = mid[k]
    return motion_clear(relative, a, left, depth+1) and motion_clear(relative, right, b, depth+1)


def rim_height_gap(relative, q):
    """Vertical gap along the vessel z axis above the bucket's projected footprint."""
    m = relative @ bucket_frame(q)
    corners = CORNERS @ m[:3, :3].T + m[:3, 3]
    low, high = corners.min(axis=0), corners.max(axis=0)
    overlap = (RIM_X[1:] >= low[0]) & (RIM_X[:-1] <= high[0])
    if low[1] > VESSEL[1, 1] or high[1] < VESSEL[0, 1] or not overlap.any():
        return None
    return float(low[2] - max(RIM_TOP[overlap]))


BED_CENTER = np.array([1.55, .017])
BUCKET_CENTER = BUCKET.mean(axis=0)
CENTER_TOL = .10


def center_offset(relative, q):
    pose = relative @ bucket_frame(q)
    return (pose[:3, :3] @ BUCKET_CENTER + pose[:3, 3])[:2] - BED_CENTER


def pouring_profile(relative, center, dump):
    """Track the center of the bed and the rim height while opening the bucket."""
    for height in np.linspace(POUR_GAP, MARGIN, 6):
        path = _profile_at_height(relative, center, dump, height)
        if path is not None:
            return path
    return None


def _profile_at_height(relative, center, dump, height):
    path = np.linspace(center, dump, 33)
    seed = np.array(center[:3])
    for q in path:
        def residual(angles):
            q[:3] = angles
            pose = relative @ bucket_frame(q)
            corners = CORNERS @ pose[:3, :3].T + pose[:3, 3]
            mid = corners.mean(axis=0)
            return [*(mid[:2]-BED_CENTER), corners[:,2].min()-RIM_TOP[0]-height]
        result = least_squares(residual, seed, bounds=([center[0]-.3,-1.05,.65],
                                                       [center[0]+.3,-.20,2.50]))
        q[:3] = seed = result.x
        gap = rim_height_gap(relative,q)
        if (np.linalg.norm(result.fun) > .02 or gap is None or gap < MARGIN or abs(gap-height) > .025):
            return None
    if not all(motion_clear(relative, a, b) for a,b in zip(path, path[1:])):
        return None
    return path


# Most of the recorded soil transfer occurred near this bucket angle.
RELEASE_CURL = 1.0


def fixed_pouring_profile(relative, center, dump):
    """Aim the bucket at bed center during release, then verify its entire arc."""
    seed = (*center[:3], RELEASE_CURL)
    for height in (POUR_GAP, POUR_GAP+.05, POUR_GAP+.10):
        def residual(angles):
            q = (*angles, RELEASE_CURL)
            gap = rim_height_gap(relative, q)
            return [*center_offset(relative, q), (gap if gap is not None else 0.)-height]

        result = least_squares(residual, seed[:3], bounds=(
            [center[0]-.3, -1.05, .65], [center[0]+.3, -.20, 2.50]))
        if np.linalg.norm(result.fun) > .02:
            continue
        path = np.array([(*result.x, curl) for curl in np.linspace(center[3], dump[3], 25)])
        if all(motion_clear(relative, a, b) for a, b in zip(path, path[1:])):
            return path
    return None


def guarded_step(relative, measured, previous, desired, limit):
    """Choose a certified command inside this tick's speed-limited joint box."""
    previous = np.asarray(previous)
    low, high = previous-limit, previous+limit
    target = np.clip(desired, low, high)
    if motion_clear(relative, measured, target):
        return target
    # The closest reachable command to feedback has minimal per-axis lead.
    nearest = np.clip(measured, low, high)
    for fraction in (.75, .5, .25, 0.):
        candidate = nearest + fraction*(target-nearest)
        if motion_clear(relative, measured, candidate):
            return candidate
    if motion_clear(relative, measured, previous):
        return previous.copy()
    return None
