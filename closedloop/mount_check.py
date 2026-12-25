"""Mount check of a fixed camera: registers the first picture of an episode to a commissioning picture of the rig.

Commissioning picture = median first frame of the 10 calibration demonstrations of the other task (same camera, same start pose).
Limits: 5 mm on the table plane or 2 degrees.
"""
import cv2
import numpy as np

PX_PER_M = 120 / np.tan(np.radians(39.0)) / 0.8
LIMIT_PX, LIMIT_DEG = 0.005 * PX_PER_M, 2.0
cv2.setNumThreads(1)


def gray(x):
    return cv2.GaussianBlur(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY), (3, 3), 0)


def commission(first_frames):
    return np.median(first_frames, 0).astype(np.uint8)


def shift(ref, x):
    """(pixels at the picture centre, degrees, correlation): ECC refinement from the better of the identity and an ORB + RANSAC start."""
    A, B = gray(ref), gray(x)
    orb = cv2.ORB_create(1500, fastThreshold=5)
    (ka, da), (kb, db) = orb.detectAndCompute(A, None), orb.detectAndCompute(B, None)
    starts = [np.eye(2, 3, dtype=np.float32)]
    if da is not None and db is not None:
        m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
        if len(m) >= 6:
            cv2.setRNGSeed(0)
            M, _ = cv2.estimateAffinePartial2D(np.float32([ka[i.queryIdx].pt for i in m]), np.float32([kb[i.trainIdx].pt for i in m]), ransacReprojThreshold=2.0)
            if M is not None:
                M[:, :2] /= np.hypot(M[0, 0], M[1, 0])
                starts.append(M.astype(np.float32))
    best = (-1, None)
    for M in starts:
        try:
            c, W = cv2.findTransformECC(A, B, M.copy(), cv2.MOTION_EUCLIDEAN, (3, 200, 1e-6), None, 5)
        except cv2.error:
            continue
        if c > best[0]:
            best = (c, W)
    if best[1] is None or best[0] < 0.6:
        return np.inf, np.inf, float(best[0])
    c, W = best
    centre = np.array([A.shape[1] / 2, A.shape[0] / 2, 1.0])
    return float(np.linalg.norm(W @ centre - centre[:2])), float(abs(np.degrees(np.arctan2(W[1, 0], W[0, 0])))), float(c)


def moved(ref, x):
    px, deg, _ = shift(ref, x)
    return bool(px > LIMIT_PX or deg > LIMIT_DEG)
