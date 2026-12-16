#!/usr/bin/env python3
"""Helpers for the Unified CVO Docker demo.

Sub-commands:
  make-gt SRC OUT          write OUT = T_gt * SRC (ASCII PCD, colors kept) and
                           print T_gt
  transform LOG            print the 4x4 matrix after "Transform is" in LOG
  residual N_TGT PCD       mean nearest-neighbour distance from the first
                           N_TGT points of a stacked PCD (moved target) to the
                           remaining points (source)
  gt-error LOG             rotation (deg) / translation (m) error of the CVO
                           result in LOG against T_gt
"""
import sys

import numpy as np
from scipy.spatial import cKDTree

# Known rigid motion applied to demo_data/source.pcd (about 10 deg, 0.26 m).
GT_EULER_DEG = (3.0, -4.0, 8.0)
GT_TRANS = (0.20, -0.10, 0.12)


def rot_xyz(deg):
    """Extrinsic x-y-z Euler angles (degrees) -> 3x3 rotation, Rz @ Ry @ Rx."""
    ax, ay, az = np.radians(deg)
    rx = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]])
    ry = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0], [-np.sin(ay), 0, np.cos(ay)]])
    rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
    return rz @ ry @ rx


def gt_matrix():
    mat = np.eye(4)
    mat[:3, :3] = rot_xyz(GT_EULER_DEG)
    mat[:3, 3] = GT_TRANS
    return mat


def read_pcd(path):
    """Read an ASCII PCD; return (header lines, float xyz array, raw rows)."""
    with open(path, encoding="ascii") as handle:
        lines = handle.read().splitlines()
    header, data_start = [], 0
    for i, line in enumerate(lines):
        header.append(line)
        if line.startswith("DATA"):
            if "ascii" not in line:
                raise ValueError(path + ": only ASCII PCD supported")
            data_start = i + 1
            break
    rows = [ln.split() for ln in lines[data_start:] if ln.strip()]
    xyz = np.array([[float(v) for v in r[:3]] for r in rows])
    return header, xyz, rows


def make_gt(src, out):
    header, xyz, rows = read_pcd(src)
    mat = gt_matrix()
    moved = xyz @ mat[:3, :3].T + mat[:3, 3]
    with open(out, "w", encoding="ascii") as handle:
        handle.write("\n".join(header) + "\n")
        for p, r in zip(moved, rows):
            handle.write("%.7f %.7f %.7f %s\n" % (p[0], p[1], p[2], " ".join(r[3:])))
    print("T_gt (source -> target):")
    print(np.array2string(mat, precision=5, suppress_small=True))


def parse_transform(log):
    with open(log, encoding="utf-8", errors="replace") as handle:
        lines = handle.read().splitlines()
    for i, line in enumerate(lines):
        if line.startswith("Transform is"):
            first = line[len("Transform is"):].split()
            rows = [first] + [lines[i + k].split() for k in range(1, 4)]
            return np.array([[float(v) for v in r] for r in rows])
    raise ValueError("no 'Transform is' in " + log)


def residual(n_tgt, pcd):
    _, xyz, _ = read_pcd(pcd)
    tgt, src = xyz[:n_tgt], xyz[n_tgt:]
    dist, _ = cKDTree(src).query(tgt)
    print("%.5f" % dist.mean())


def gt_error(log):
    # CVO returns the pose that moves the target cloud onto the source, i.e.
    # it should be inv(T_gt); result * T_gt should be the identity.
    err = parse_transform(log) @ gt_matrix()
    rot = err[:3, :3]
    # atan2 form stays accurate for tiny angles (arccos of the trace does not)
    skew = np.array([rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]])
    angle = np.arctan2(np.linalg.norm(skew) / 2.0, (np.trace(rot) - 1.0) / 2.0)
    print("%.4f %.5f" % (np.degrees(angle), np.linalg.norm(err[:3, 3])))


def main(argv):
    if len(argv) < 2:
        sys.exit(__doc__)
    cmd = argv[1]
    if cmd == "make-gt":
        make_gt(argv[2], argv[3])
    elif cmd == "transform":
        print(np.array2string(parse_transform(argv[2]), precision=5, suppress_small=True))
    elif cmd == "residual":
        residual(int(argv[2]), argv[3])
    elif cmd == "gt-error":
        gt_error(argv[2])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv)
