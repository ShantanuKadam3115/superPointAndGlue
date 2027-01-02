from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from matplotlib import pyplot as plt

from models.superpoint import SuperPoint        # third_party/SuperGluePretrainedNetwork
from vslam.config import data_root_path
from vslam.kitti_io import load_image

## Try changing these two (phase 2 "Try" item) and rerun
KEYPOINT_THRESHOLD = 0.005   # min heatmap probability for a keypoint (default 0.005)
NMS_RADIUS = 4               # no two keypoints closer than this, in px (default 4)
MAX_KEYPOINTS = 2048         # same budget as ORB in p1

RESULTS_DIR = Path(__file__).resolve().parent / "results"
device = "cuda" if torch.cuda.is_available() else "cpu"

seq_dir = data_root_path / "sequences/00"
I, J = 0, 1
img1 = load_image(seq_dir, I)
img2 = load_image(seq_dir, J)

## ---- 1. Build the model. Weights load from models/weights/superpoint_v1.pth.
## .eval(): inference mode (matters for layers like dropout/batch-norm; good habit).
superpoint = SuperPoint({
    "max_keypoints": MAX_KEYPOINTS,
    "keypoint_threshold": KEYPOINT_THRESHOLD,
    "nms_radius": NMS_RADIUS,
}).eval().to(device)
n_params = sum(p.numel() for p in superpoint.parameters())
print(f"SuperPoint: {n_params / 1e6:.2f} M parameters, on {device}")


## ---- 2. Image -> tensor. The network expects (batch, channels, H, W) = (1, 1, H, W),
## float32 in [0, 1]. OpenCV gives (H, W) uint8 in [0, 255].
def to_tensor(img):
    return torch.from_numpy(img).float().div(255.0)[None, None].to(device)


x1 = to_tensor(img1)
print(f"input tensor: {tuple(x1.shape)} {x1.dtype}, range {x1.min():.3f}..{x1.max():.3f}, "
      f"on {x1.device}")

## ---- 3. Run. no_grad: no gradient bookkeeping, since we are not training.
with torch.no_grad():
    out1 = superpoint({"image": x1})
    out2 = superpoint({"image": to_tensor(img2)})

## Outputs are Python lists with one tensor per image in the batch; we have one image -> [0]
print(f"\noutput keys: {list(out1.keys())}, each a {type(out1['keypoints']).__name__} "
      f"of length {len(out1['keypoints'])} (batch size)")
kpts = out1["keypoints"][0]      # (N, 2), (x, y) pixel coordinates
scores = out1["scores"][0]       # (N,) heatmap probability at each keypoint
desc = out1["descriptors"][0]    # (256, N), one column per keypoint
print(f"keypoints:   {tuple(kpts.shape)}  first row {kpts[0].tolist()} (x, y)")
print(f"scores:      {tuple(scores.shape)}  range {scores.min():.4f}..{scores.max():.4f}")
print(f"descriptors: {tuple(desc.shape)}  {desc.dtype}")

## ---- Check: (x, y) order. x must stay below the width (1241), y below the height (376).
H, W = img1.shape
print(f"\nmax x {kpts[:, 0].max():.0f} (< W = {W}), max y {kpts[:, 1].max():.0f} (< H = {H})")

## ---- Check: every descriptor has unit length, so a.b = cos(angle) and |a-b|^2 = 2 - 2 a.b
norms = desc.norm(dim=0)
print(f"descriptor norms: min {norms.min():.4f}, max {norms.max():.4f}")

print(f"\nSuperPoint keypoints: frame {I}: {len(kpts)}, frame {J}: {len(out2['keypoints'][0])} "
      f"(budget {MAX_KEYPOINTS}, threshold {KEYPOINT_THRESHOLD}, NMS radius {NMS_RADIUS})")

## ---- 4. ORB on the same frame, same budget as p1
orb = cv.ORB_create(nfeatures=MAX_KEYPOINTS)
kp_orb, des_orb = orb.detectAndCompute(img1, None)
orb_pts = np.float32([k.pt for k in kp_orb])
sp_pts = kpts.cpu().numpy()          # to numpy for OpenCV / matplotlib


def coverage(pts, cell=32):
    """Fraction of cell x cell tiles (full tiles only) with at least one keypoint."""
    rows, cols = H // cell, W // cell
    occupied = np.zeros((rows, cols), bool)
    r = (pts[:, 1] // cell).astype(int)
    c = (pts[:, 0] // cell).astype(int)
    keep = (r < rows) & (c < cols)
    occupied[r[keep], c[keep]] = True
    return occupied.mean()


cov_orb, cov_sp = coverage(orb_pts), coverage(sp_pts)
print(f"\n{'':<12}{'keypoints':>10}{'coverage (32 px tiles)':>25}{'bytes / descriptor':>21}")
print(f"{'ORB':<12}{len(orb_pts):>10}{cov_orb:>25.1%}{des_orb.nbytes // len(des_orb):>21}")
print(f"{'SuperPoint':<12}{len(sp_pts):>10}{cov_sp:>25.1%}"
      f"{desc.element_size() * desc.shape[0]:>21}")

## ---- Plot: same frame, one panel per detector
fig, axes = plt.subplots(2, 1, figsize=(13, 8))
for ax, pts, color, name, cov in [(axes[0], orb_pts, "#257de0", "ORB", cov_orb),
                                  (axes[1], sp_pts, "#f47230", "SuperPoint", cov_sp)]:
    ax.imshow(img1, cmap="gray")
    ax.scatter(pts[:, 0], pts[:, 1], s=6, c=color, linewidths=0)
    ax.set_title(f"{name}: {len(pts)} keypoints, {cov:.0%} of 32x32 tiles covered")
    ax.axis("off")
fig.suptitle(f"KITTI 00, frame {I}")
fig.tight_layout()

RESULTS_DIR.mkdir(exist_ok=True)
save_path = RESULTS_DIR / "p2_keypoints_orb_vs_superpoint.png"
fig.savefig(save_path, dpi=120, bbox_inches="tight")
print(f"\nsaved {save_path}")
plt.show()
