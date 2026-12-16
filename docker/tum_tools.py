#!/usr/bin/env python3
"""TUM RGB-D helpers for the Unified CVO demo.

  prepare SEQ_DIR            write SEQ_DIR/assoc.txt (rgb/depth pairs, max dt
                             0.02 s, the TUM associate.py rule) and
                             SEQ_DIR/cvo_calib.txt (fr1 intrinsics as in the
                             upstream README), the files TumHandler reads
  rpe GT EST [DELTA_S]       RMSE of the relative pose error over DELTA_S
                             seconds (default 1.0): translational drift in
                             m/s and rotational drift in deg/s, as in the
                             TUM benchmark evaluate_rpe.py (--delta 1
                             --delta_unit s), all pose pairs
"""
import os
import sys

import numpy as np

FR1_CALIB = "517.3 516.5 318.6 255.3 5000.0 640 480\n"


def read_list(path):
    out = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            out.append((float(parts[0]), parts))
    return out


def prepare(seq):
    rgb = read_list(os.path.join(seq, "rgb.txt"))
    dep = read_list(os.path.join(seq, "depth.txt"))
    dep_t = np.array([t for t, _ in dep])
    used, pairs = set(), []
    for t, parts in rgb:
        k = int(np.argmin(np.abs(dep_t - t)))
        if abs(dep_t[k] - t) < 0.02 and k not in used:
            used.add(k)
            pairs.append("%s %s %s %s\n" % (parts[0], parts[1], dep[k][1][0], dep[k][1][1]))
    with open(os.path.join(seq, "assoc.txt"), "w", encoding="utf-8") as handle:
        handle.writelines(pairs)
    with open(os.path.join(seq, "cvo_calib.txt"), "w", encoding="utf-8") as handle:
        handle.write(FR1_CALIB)
    print("%d rgb/depth pairs" % len(pairs))


def quat_to_mat(tx, ty, tz, qx, qy, qz, qw):
    q = np.array([qw, qx, qy, qz]) / np.linalg.norm([qw, qx, qy, qz])
    w, x, y, z = q
    mat = np.eye(4)
    mat[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                   [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                   [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    mat[:3, 3] = [tx, ty, tz]
    return mat


def read_traj(path):
    stamps, poses = [], []
    for t, parts in read_list(path):
        stamps.append(t)
        poses.append(quat_to_mat(*[float(v) for v in parts[1:8]]))
    return np.array(stamps), poses


def rot_angle(rot):
    skew = np.array([rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]])
    return np.arctan2(np.linalg.norm(skew) / 2.0, (np.trace(rot) - 1.0) / 2.0)


def rpe(gt_path, est_path, delta):
    gt_t, gt_p = read_traj(gt_path)
    est_t, est_p = read_traj(est_path)
    # associate every estimated stamp with the closest ground-truth stamp
    idx = [int(np.argmin(np.abs(gt_t - t))) for t in est_t]
    ok = [i for i, k in enumerate(idx) if abs(gt_t[k] - est_t[i]) < 0.02]
    trans, rots = [], []
    for a in ok:
        later = [b for b in ok if est_t[b] >= est_t[a] + delta]
        if not later:
            break
        b = later[0]
        dt = est_t[b] - est_t[a]
        rel_est = np.linalg.inv(est_p[a]) @ est_p[b]
        rel_gt = np.linalg.inv(gt_p[idx[a]]) @ gt_p[idx[b]]
        err = np.linalg.inv(rel_gt) @ rel_est
        trans.append(np.linalg.norm(err[:3, 3]) / dt)
        rots.append(np.degrees(rot_angle(err[:3, :3])) / dt)
    trans, rots = np.array(trans), np.array(rots)
    print("pairs %d poses %d trans_rmse_m_per_s %.4f rot_rmse_deg_per_s %.4f"
          % (len(trans), len(est_t), np.sqrt(np.mean(trans ** 2)), np.sqrt(np.mean(rots ** 2))))


def main(argv):
    if len(argv) == 3 and argv[1] == "prepare":
        prepare(argv[2])
    elif len(argv) >= 4 and argv[1] == "rpe":
        rpe(argv[2], argv[3], float(argv[4]) if len(argv) > 4 else 1.0)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv)
