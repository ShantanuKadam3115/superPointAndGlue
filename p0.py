import numpy as np
import torch

from vslam.config import data_root_path
from vslam.kitti_io import load_calib, load_image, load_poses
from vslam.metrics import rotation_angle_deg

## ---- 1. Environment: is the GPU visible to PyTorch?
print(f"torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name}, {props.total_memory / 2**30:.1f} GB, "
          f"compute capability {props.major}.{props.minor}")
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"device: {device}")

## ---- 2. The pair used in every phase: KITTI 00, left camera, frames 0 and 1
seq_dir = data_root_path / "sequences/00"
I, J = 0, 1
img1 = load_image(seq_dir, I)
img2 = load_image(seq_dir, J)
print(f"\nimages: {img1.shape} {img1.dtype}, value range {img1.min()}..{img1.max()}")

K, _ = load_calib(seq_dir / "calib.txt")
print(f"K:\n{K}")

## ---- 3. Ground-truth motion from frame I to frame J
## KITTI gt[k] maps camera-k coords -> world (frame-0) coords, so inv(gt[I]) @ gt[J]
## maps frame J -> frame I. OpenCV's (R, t) map frame I -> frame J (X_J = R X_I + t),
## so the GT to compare against is the inverse of that.
gt = load_poses(data_root_path / "poses/00.txt")
T_gt = np.linalg.inv(np.linalg.inv(gt[I]) @ gt[J])
R_gt, t_gt = T_gt[:3, :3], T_gt[:3, 3]

## Monocular methods only recover the direction of t, so keep the unit vector too
step = np.linalg.norm(t_gt)
t_gt_hat = t_gt / step
print(f"\nGT motion {I} -> {J}:")
print(f"  rotation:    {rotation_angle_deg(R_gt):.3f} deg")
print(f"  step length: {step:.3f} m")
print(f"  t direction: {np.round(t_gt_hat, 3)}  (camera frame: x right, y down, z forward)")

## t points *backward* (z < 0) although the car drives forward: t moves the points,
## not the camera. The camera centre of frame J, seen from frame I, is C = -R^T t.
C_J = -R_gt.T @ t_gt
print(f"  camera J centre in frame I: {np.round(C_J, 3)} m  (z > 0: moved forward)")
