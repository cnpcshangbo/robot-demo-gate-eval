"""Checks on synthetic motion with known answers. No data files needed except the configs."""
import numpy as np
from scipy.spatial.transform import Rotation

from closedloop import defects
from closedloop.analyze import holm
from demogate.gates import LAG_LIMIT_S, Engine, agree, cluster_bootstrap, verdict, windows

REF = dict(flow_med=[2.0, 2.0, 2.0], f_rest=0.5, div_flow=0.5, curv=0.020, hold_flow=0.5)


def motion(fps=30, seconds=20, seed=0):
    """Smooth arm motion whose wrist-camera flow follows the rotation speed."""
    n, t, g = int(fps * seconds), np.arange(int(fps * seconds)) / fps, np.random.default_rng(seed)
    f, h = g.uniform(0.1, 0.6, (2, 3, 3)), g.uniform(0, 6, (2, 3, 3))
    wave = lambda i, a: a * np.sin(2 * np.pi * f[i][:, :, None] * t + h[i][:, :, None]).sum(1).T
    q = Rotation.from_rotvec(wave(1, 0.15)).as_quat()
    a = dict(p=wave(0, 0.03), q=q, ts=t, fps=float(fps))
    w = np.nan_to_num(Engine(fps).kin(a)["w"])
    return dict(a, fo=np.tile((5 * w + 0.6)[:, None], (1, 6)), fx=np.tile(g.uniform(0.6, 3, n)[:, None], (1, 6)))


def score(a, rule="v1"):
    E = Engine(a["fps"], rule)
    return E.score(a, E.kin(a), REF)


def test_clean_motion_is_silent_at_every_frame_rate():
    for fps in (15, 20, 30, 50):
        assert not score(motion(fps))["mask"].any()


def test_frozen_pose_with_moving_camera_is_masked_exactly():
    a = motion()
    a["p"][200:230], a["q"][200:230] = a["p"][199], a["q"][199]
    g = score(a)
    assert g["F"]["HOLD"][200:230].all() and g["abort"].any() and not g["mask"][:195].any()


def test_resting_encoder_arm_is_a_hold_only_under_the_original_rule():
    a = motion()
    a["p"][200:290], a["q"][200:290], a["fo"][200:290] = a["p"][199], a["q"][199], 0.1
    assert score(a, "v1")["cause"]["HOLD"].any() and not score(a, "v2")["cause"]["HOLD"][225:290].any()


def test_jump_is_masked():
    a = motion()
    a["p"][300:303] += [0.0, 0.0, 0.12]
    assert score(a)["mask"][[300, 303]].all()


def test_constant_world_offset_is_invisible():
    a = motion()
    b = dict(a, p=a["p"] + [0.1, 0.0, 0.0])
    assert np.array_equal(score(a)["mask"], score(b)["mask"])


def test_late_camera_is_found():
    a, E = motion(seconds=30), Engine(30)
    lag = lambda d: E.lag_agree(E.stats(dict(a, fo=np.roll(a["fo"], d, 0)), E.kin(a)), 0.0)
    assert lag(0) < LAG_LIMIT_S * 30 < lag(4)


def test_agreement_needs_same_sign_and_enough_correlation():
    assert agree([3, 2, 4], [0.9, 0.9, 0.9]) == 2 and agree([3, -2, 4], [0.9, 0.9, 0.9]) == 0 and np.isnan(agree([3, 2, 4], [0.9, 0.1, 0.9]))


def test_windows_and_verdict():
    bad = np.zeros(100, bool)
    bad[40:51] = True
    assert windows(bad)[0] and not windows(bad)[1] and not windows(bad)[40]
    arm = dict(mask=np.zeros(100, bool), corr=np.zeros(100, bool), flags={}, dead_action=False, dead_grip=False, swapped=False)
    assert verdict([arm]) == "PASS" and verdict([dict(arm, swapped=True)]) == "REJECT_RETRY" and verdict([dict(arm, dead_grip=True)]) == "REVIEW_QUEUE"


def test_bootstrap_counts_episodes_not_rows():
    x = np.repeat([1, 0, 1, 0], 100)
    r, lo, hi, k, n = cluster_bootstrap(x, np.ones(400), np.repeat(range(4), 100))
    assert (r, k, n) == (0.5, 200, 400) and lo == 0 and hi == 1


def test_holm():
    assert holm(dict(a=0.01, b=0.04, c=0.03)) == dict(a=0.03, c=0.06, b=0.06)


def test_defect_doses_are_nested_and_logged():
    assert set(defects.affected("lag", 1, 10)) < set(defects.affected("lag", 1, 40))
    q = np.cumsum(np.random.default_rng(0).normal(size=(50, 400, 14)), 1) * 0.01
    q2, _, log = defects.make(defects.CONDITIONS["D2_40"], q, q, 20261222, q.reshape(-1, 14).std(0))
    assert log["freeze"].any(1).sum() == 20 and np.array_equal(q2[~log["freeze"]], q[~log["freeze"]])
