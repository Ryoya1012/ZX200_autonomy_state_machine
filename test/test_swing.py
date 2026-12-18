from zx200_autonomy.live_arm import advance_swing, cruise_swing_limit


def test_swing_slew_reversal_and_stalled_feedback():
    q = v = 0.
    for goal in [3.] * 180 + [-2.] * 180:
        new_q, new_v = advance_swing(q, 0., goal, v, .05, 1.35)
        assert abs(new_v - v) <= .25 * .05 + 1e-10
        assert abs(new_q-q) <= .80 * .05 + 1e-10
        assert abs(new_q) <= .18 + 1e-8
        q, v = new_q, new_v


def test_sample_speed_cap_during_following_motion():
    q = v = measured = rate = peak = 0.
    for _ in range(200):
        q, v = advance_swing(q, measured, 3., v, .05, 1.35, rate)
        rate = 1.5*(q-measured)
        measured += .05*rate
        peak = max(peak, abs(v))
    assert .50 < peak <= .80

def test_cruise_swing_speed_is_symmetric_in_both_directions():
    for start, goal in [(0., 3.), (3., 0.)]:
        speeds = [cruise_swing_limit(start, goal, start+(goal-start)*i/100) for i in range(101)]
        assert speeds[0] == .12
        assert speeds[:51] == sorted(speeds[:51])
        assert max(speeds) == .80
        assert max(abs(a-b) for a,b in zip(speeds,reversed(speeds))) < 1e-12


def test_four_axis_sigmoid_preserves_velocity_on_mid_motion_reversal():
    import numpy as np
    from zx200_autonomy.live_arm import SigmoidReference

    dt = .01
    profile = SigmoidReference([0.]*4)
    target = np.array([2., 1., -1.2, 1.1])
    initial = [profile.update(target, 1., dt) for _ in range(80)]
    reverse = [profile.update(-target, 1., dt) for _ in range(500)]
    velocity = np.diff(np.vstack(([0.]*4, initial, reverse)),axis=0)/dt
    assert np.all(np.abs(velocity[0]) < .001)
    assert np.max(abs(velocity[:, 0])) <= .8+1e-9
    assert np.max(abs(velocity)) <= .8+1e-9
    assert np.max(abs(velocity[80]-velocity[79])) < .002
    np.testing.assert_allclose(reverse[-1][1:], -target[1:], atol=1e-6)



def test_cutting_curve_passes_entry_without_stopping():
    import numpy as np
    from zx200_autonomy.live_arm import CuttingCurve
    from zx200_autonomy.planned_cycle import Segment

    stages = [Segment(str(i), (0., -.1*i, .3*i, .4*i), 1., .1, .1)
              for i in (1, 2, 3)]
    curve = CuttingCurve(np.zeros(4), stages, {s.name:s.angles for s in stages})
    measured = np.zeros(4)
    for end in curve.ends[:-1]:
        while curve.phase < end:
            measured = curve.step(measured, .05)
        assert curve.curve.derivative()(end)[3] > .1
    while curve.phase < curve.ends[-1]:
        measured = curve.step(measured, .05)
    np.testing.assert_allclose(measured, stages[-1].angles)


def test_swing_calibration_tracks_peak_displacement_separately_by_load():
    import math
    from zx200_autonomy.live_arm import SwingCalibration

    cal = SwingCalibration()
    cal.begin((0., 0., 0., math.pi-.001))
    cal.limit('carry_arc', (.003, 0., 0., -math.pi+.001))
    cal.finish('carry_arc')
    assert cal.caps['carry_arc'] > cal.caps['return_arc']
    cal.begin((0., 0., 0., 0.))
    assert cal.limit('carry_arc', (.018, 0., 0., 0.)) == .12
    assert cal.limit('carry_arc', (0., 0., 0., 0.)) == .12
    cal.finish('carry_arc')
    assert cal.caps['carry_arc'] < cal.caps['return_arc']


def test_boom_lowers_through_swing_handover_in_both_directions():
    from zx200_autonomy.live_arm import bed_approach_target

    for yaw, sign in [(3.1, 1.), (-3.1, -1.)]:
        carry = (yaw-sign*.1, -.91, 1.49, 2.14)
        center = (yaw, -.48, 1.15, 2.18)
        def target(remaining):
            return bed_approach_target(carry, center, yaw-sign*remaining)
        assert target(1.1)[1:] == carry[1:]
        assert carry[1] < target(.7)[1] < target(.35)[1] < target(.1)[1] < center[1]
        assert abs(target(.349)[1]-target(.351)[1]) < .002
        assert max(abs(a-b) for a,b in zip(target(0.), center)) < 1e-12


def test_bucket_opening_speed_and_smooth_endpoints():
    from zx200_autonomy.live_arm import bucket_opening_angle

    for start, end in ((1.74, -.47), (.02, .015), (.2, .2)):
        dt = .001
        samples = [bucket_opening_angle(start, end, i*dt) for i in range(4001)]
        rates = [(a-b)/dt for a, b in zip(samples, samples[1:])]
        assert samples[0] == start and samples[-1] == end
        assert min(rates) >= -1e-10 and max(rates) <= .80+1e-10
        if start == 1.74:
            assert rates[0] < .001 and abs(rates[200]-.80) < 1e-8
