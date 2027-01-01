import cv2 as cv
import numpy as np

from vslam.config import data_root_path
from vslam.features import detect, match_descriptors
from vslam.geometry import estimate_relative_pose
from vslam.kitti_io import load_calib, load_image, load_poses
from vslam.metrics import rotation_angle_deg

## ---- Setup (same as p0): the pair, K and the GT motion I -> J in OpenCV's convention
seq_dir = data_root_path / "sequences/00"
I, J = 0, 1
img1 = load_image(seq_dir, I)
img2 = load_image(seq_dir, J)
K, _ = load_calib(seq_dir / "calib.txt")

gt = load_poses(data_root_path / "poses/00.txt")
T_gt = np.linalg.inv(np.linalg.inv(gt[I]) @ gt[J])
R_gt, t_gt = T_gt[:3, :3], T_gt[:3, 3]
t_gt_hat = t_gt / np.linalg.norm(t_gt)

## ---- 1. Detect + describe. 2048 = the keypoint budget SuperPoint gets in phase 2,
## so both methods start from the same number of candidates.
orb = cv.ORB_create(nfeatures=2048)
bf = cv.BFMatcher(cv.NORM_HAMMING)

pts1, des1 = detect(img1, orb)
pts2, des2 = detect(img2, orb)
print(f"ORB keypoints: {len(pts1)} / {len(pts2)}, descriptors {des1.shape} {des1.dtype} "
      f"({des1.shape[1] * 8} bits each)")

## ---- 2. Match: kNN (k=2) on Hamming distance + Lowe's ratio test
idx1, idx2 = match_descriptors(des1, des2, bf, ratio=0.75)
m1, m2 = pts1[idx1], pts2[idx2]
print(f"matches after ratio test: {len(m1)}")

## ---- 3. Pose: 5-point RANSAC (1 px) + cheirality. X_J = R X_I + t, |t| = 1
R_est, t_est, inliers = estimate_relative_pose(m1, m2, K, threshold=1.0)
print(f"RANSAC inliers: {inliers.sum()} / {len(m1)} ({inliers.mean():.1%})")

## ---- 4. Compare with GT. Only the direction of t is observable (mono: no scale)
rot_err = rotation_angle_deg(R_gt.T @ R_est)
t_est_hat = t_est.ravel() / np.linalg.norm(t_est)
t_err = np.degrees(np.arccos(np.clip(t_gt_hat @ t_est_hat, -1.0, 1.0)))

print(f"\nGT  t direction: {np.round(t_gt_hat, 3)}")
print(f"est t direction: {np.round(t_est_hat, 3)}")
print(f"rotation error:        {rot_err:.3f} deg  (GT rotation is {rotation_angle_deg(R_gt):.3f} deg)")
print(f"translation dir error: {t_err:.3f} deg")

## ---- 5. Match quality without RANSAC: distance of each match to its GT epipolar line.
## The pose above depends on which model RANSAC happens to pick; this does not.
## E_gt = [t]x R maps a point in image I to its epipolar line in image J: l = F x_I.
tx = np.array([[0, -t_gt_hat[2], t_gt_hat[1]],
               [t_gt_hat[2], 0, -t_gt_hat[0]],
               [-t_gt_hat[1], t_gt_hat[0], 0]])
F_gt = np.linalg.inv(K).T @ tx @ R_gt @ np.linalg.inv(K)
x1 = np.hstack([m1, np.ones((len(m1), 1))])
x2 = np.hstack([m2, np.ones((len(m2), 1))])
lines = x1 @ F_gt.T
epi_dist = np.abs(np.sum(x2 * lines, axis=1)) / np.linalg.norm(lines[:, :2], axis=1)

## KITTI GT poses are not pixel-accurate (the median correct match is ~1 px off), so use 3 px
print(f"\nmatches within 3 px of GT epipolar line: {(epi_dist < 3).sum()} / {len(m1)} "
      f"({(epi_dist < 3).mean():.1%}), median distance {np.median(epi_dist):.2f} px")
print(f"RANSAC inliers that are GT-consistent: {(epi_dist[inliers] < 3).sum()} / {inliers.sum()}")

## ---- Results table, one row per phase. OpenCV's RANSAC is seeded, so reruns give the same numbers.
##
## | Phase | Method  | Keypoints   | Matches | Inliers | GT-consistent (3 px) | Rot err [deg] | t dir err [deg] |
## |-------|---------|-------------|---------|---------|----------------------|---------------|-----------------|
## | 1     | ORB+BF  | 2048 / 2048 |         |         |                      |               |                 |
