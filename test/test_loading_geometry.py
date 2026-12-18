import math

import numpy as np

from zx200_autonomy.loading_geometry import MARGIN, Y, Z, RELEASE_CURL, fixed_pouring_profile, center_offset, clearance, joint, motion_clear, pouring_profile, rim_height_gap


def test_guard_covers_between_endpoints_and_can_raise_boom():
    truck = joint((-8.43, 0., -1.45), Z, math.pi)
    relative = np.linalg.inv(truck @ joint((-3.0153, 0., .94605), Y, 0.))
    start, end = (2.5, -.42, 1.26, 2.18), (3.8, -.42, 1.26, 2.18)
    assert min(clearance(relative, start), clearance(relative, end)) > MARGIN
    assert not motion_clear(relative, start, end)
    center, dump = (math.pi, -.53, 1.71, 2.18), (math.pi, -.50, 1.65, -.47)
    arc = pouring_profile(relative, center, dump)
    assert arc is not None
    assert max(np.linalg.norm(center_offset(relative, q)) for q in arc) < .02
    gaps = [rim_height_gap(relative, q) for q in arc]
    assert min(gaps) >= .495 and max(gaps) < .52
    assert abs(gaps[-1]-.50) < .01
    assert all(motion_clear(relative, a, b) for a, b in zip(arc, arc[1:]))

def test_fixed_bucket_release():
    truck = joint((-8.43, 0., -1.45), Z, math.pi)
    relative = np.linalg.inv(truck @ joint((-3.0153, 0., .94605), Y, 0.))
    arc = fixed_pouring_profile(relative, (math.pi, -.53, 1.71, 1.74),
                                (math.pi, -.50, 1.65, -.47))
    assert arc is not None and np.all(arc[:, :3] == arc[0, :3])
    release = (*arc[0, :3], RELEASE_CURL)
    assert np.linalg.norm(center_offset(relative, release)) < .02
    assert abs(rim_height_gap(relative, release)-.50) < .01
    assert all(motion_clear(relative, a, b) for a, b in zip(arc, arc[1:]))
