---
venue: ICRA
year: 2021
repo: UMich-CURLY__unified_cvo
url: https://github.com/UMich-CURLY/unified_cvo
commit: fc9f476
paper: A New Framework for Registration of Semantic Point Clouds from Stereo and RGB-D Cameras
languages: C++, CUDA, Python
ros: none
upstream_docker: "none in repo (README points to UMich-CURLY/docker_images cvo_gpu: cudagl 11.3 / Ubuntu 18.04 with source-built PCL, Ceres, yaml-cpp; not used)"
replication_files: Dockerfile, docker/run_demo.sh, docker/cvo_demo_tools.py, docker/run_tum.sh, docker/tum_tools.py, docker/compat.cmake, docker/compat_include/opencv/cv.h
base_image: nvidia/cuda:11.1.1-devel-ubuntu20.04
gpu_required: "yes"
data: "bundled demo_data PCDs; downloaded TUM RGB-D fr1/desk (344 MB) for the paper comparison"
demo: "README example (color CVO on demo_data/source.pcd + target.pcd), ground-truth check (source moved by a known 10 deg / 0.26 m transform, recovered by geometric and color CVO); optional run_tum.sh: frame-to-frame Color CVO on TUM fr1/desk with RPE"
run_command: "docker build --build-arg MAKE_JOBS=3 -t osrr/umich-curly__unified_cvo:demo . && docker run --rm --cpus=3 --gpus all osrr/umich-curly__unified_cvo:demo"
result: partial
result_detail: "README pair registered (mean NN distance 4.74 -> 1.24 m); known 10 deg / 0.26 m motion recovered to 0.024 deg / 4.0 mm (geometric) and 0.013 deg / 2.3 mm (color); TUM fr1/desk full sequence frame-to-frame Color CVO RPE 0.0372 m/s, 2.155 deg/s vs paper Table II 0.0384 m/s, 2.142 deg/s; semantic CVO and KITTI (Table I) not run (needs semantic network outputs + KITTI stereo)"
fixes: "Ubuntu 20.04 packages instead of upstream's source-built deps (TBB 2020 keeps task_scheduler_init); CMake include injects find_package(Qt5 Core) (CMakeLists reads Qt5::Core properties without finding Qt) and a Ceres::ceres alias for Ceres 1.14; <opencv/cv.h> shim for OpenCV 4; only 3 demo targets built; assoc.txt/cvo_calib.txt generated for TUM"
image_size: 9.2 GB
build_minutes: 12
work_minutes: 80
date: "2026-12-16"
---

## Summary

Unified CVO registers point clouds by maximising the RKHS inner product of their function representations (kernels
on geometry, color and semantics) over SE(3), with a decaying lengthscale; the implementation is CUDA. The library
and three upstream executables (`cvo_align_gpu_two_color_pcd`, `cvo_align_gpu_two_pcd`, `cvo_align_gpu_rgbd`) were
built in an Ubuntu 20.04 / CUDA 11.1 image with only build-system shims (no upstream source change). The default
container runs the README example and a known-transform check and prints `[demo] RESULT: PASS`. `docker/run_tum.sh`
runs the paper's TUM RGB-D setting (frame-to-frame Color CVO, previous result as initial guess) on fr1/desk and
computes the RMSE of the relative pose error per second, compared with Table II of the paper.

## Repository

- Branch `multiframe` at `fc9f476`; C++/CUDA library (`src/cvo/CvoGPU*.cu`), ~45 experiment mains, YAML parameter
  sets, batch scripts for KITTI/TUM/TartanAir with hard-coded author paths, KITTI ground truth and result
  trajectories, bundled `demo_data/source.pcd` (523 pts) / `target.pcd` (1080 pts).
- No Dockerfile in the repo; README points to `UMich-CURLY/docker_images/cvo_gpu` (cudagl 11.3 / 18.04, PCL 1.12.1,
  Ceres 2.1, yaml-cpp 0.7, Eigen 3.4 all built from source). Not used: too heavy and fragile (PPAs, apt keys).
- No CPU-only path: all executables use `cvo::CvoGPU` (`Cvo.cpp` CPU class is library-only). With
  `NVIDIA_VISIBLE_DEVICES=void` the binaries abort with `cudaErrorInsufficientDriver` (checked).
- Not neural-network training; semantic CVO needs per-pixel semantic distributions from an external network
  (not in the repo) and KITTI stereo, so only geometric and color CVO were run.

## Steps

1. Read README / CMakeLists (858 lines, ~30 executables, all CUDA). Chose `nvidia/cuda:11.1.1-devel-ubuntu20.04`
   (already on the host): gcc-9 default as upstream requires, TBB 2020 (the CPU `Cvo.cpp` uses
   `tbb::task_scheduler_init`, removed in oneTBB 2021, so Ubuntu 22.04 would need a patch), PCL 1.10, OpenCV 4.2,
   Ceres 1.14, yaml-cpp 0.6 from apt; Sophus 1.0.0 from the GitHub tarball. Build with `-j3`
   (`--build-arg MAKE_JOBS=3`), only the demo targets.
2. Configure error 1: `CMake Error at CMakeLists.txt:85 (get_property)` - the CMakeLists strips `-fPIC` from
   `Qt5::Core` but never calls `find_package(Qt5)`. Fix: `docker/compat.cmake` injected with
   `-DCMAKE_PROJECT_UnifiedCvo_INCLUDE` doing `find_package(Qt5 COMPONENTS Core)`.
3. Configure error 2: `Target "cvo_gpu_img_lib" links to target "Ceres::ceres" but the target was not found` -
   Ceres 1.14 exports `ceres`. Fix: INTERFACE IMPORTED alias `Ceres::ceres` in `compat.cmake`.
4. Compile error: `LidarPointType.hpp:43: fatal error: opencv/cv.h: No such file or directory` (OpenCV 4). Fix:
   `docker/compat_include/opencv/cv.h` forwarding to `<opencv2/opencv.hpp>`, added with `include_directories` in
   `compat.cmake`. Then the CUDA library and executables built (compile ~3.5 min, whole image ~12 min).
5. Demo (`docker/run_demo.sh`, `docker/cvo_demo_tools.py`): first run failed in my helper (scipy 1.3 has no
   `Rotation.as_matrix`), replaced by a numpy Euler-to-matrix; rotation error computed with atan2 (arccos of the
   trace printed 0.0000 for tiny angles). Runs as non-root user `cvo`, outputs in `$CVO_OUT_DIR` or `mktemp -d`.
6. Paper comparison: Table II of the paper (RMSE of RPE, fr1 sequences, frame to frame, no skipped images, first
   frame identity, later frames initialised with the previous result). Downloaded fr1/desk (344 MB) and added
   `cvo_align_gpu_rgbd` to the build; `docker/tum_tools.py prepare` writes the `assoc.txt` (rgb/depth association,
   dt < 0.02 s, 554 pairs) and `cvo_calib.txt` (`517.3 516.5 318.6 255.3 5000.0 640 480`, from the README) that
   `TumHandler` expects; `tum_tools.py rpe` computes the RPE over 1 s (like TUM `evaluate_rpe.py --delta 1
   --delta_unit s`, all pairs). Parameters: upstream `cvo_params/cvo_rgbd_params.yaml` (geometry + intensity, i.e.
   Color CVO), unchanged; the paper does not state its exact TUM evaluation tool or delta.
7. Full fr1/desk run: 553 frame pairs in 2971 s (about 3 s of GPU alignment per pair plus CPU point selection and
   an upstream `inner_product_cpu` call per frame, `--cpus=3`).

## Result

Default container (`docker run --rm --cpus=3 --gpus all osrr/umich-curly__unified_cvo:demo`, RTX 3090):

```
[demo] === 1. README example: color registration of demo_data/source.pcd and target.pcd ===
Start align... num_fixed is 523, num_moving is 1080
Average registration time is 15.7198
[demo] mean NN distance target->source: before 4.73540 m, after 1.24003 m
[demo] readme example: OK (clouds closer after registration)
[demo] === 2. ground-truth check: target = T_gt * source ===
[demo] geometric CVO: rotation error 0.0240 deg, translation error 0.00399 m, time 0.805282 s
[demo] geometric: OK
[demo] color CVO: rotation error 0.0129 deg, translation error 0.00231 m, time 1.09405 s
[demo] color: OK
[demo] RESULT: PASS
```

TUM fr1/desk (`docker/run_tum.sh`, full sequence, upstream `cvo_rgbd_params.yaml`):

```
554 rgb/depth pairs
[tum] 553 relative poses in 2971 s; trajectory: /out/cvo_traj.txt
[tum] RPE (delta 1 s):
pairs 523 poses 553 trans_rmse_m_per_s 0.0372 rot_rmse_deg_per_s 2.1552
```

| fr1/desk, RMSE of RPE | trans. (m/s) | rot. (deg/s) |
|---|---|---|
| Color CVO, this run | 0.0372 | 2.1552 |
| Color CVO, paper Table II | 0.0384 | 2.1422 |
| Geometric CVO, paper | 0.0493 | 2.3377 |
| DVO, paper | 0.0387 | 2.3589 |

First 50 frames only (quick check): 0.0510 m/s, 1.929 deg/s.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/UMich-CURLY__unified_cvo.git
cd UMich-CURLY__unified_cvo
docker build --build-arg MAKE_JOBS=3 -t osrr/umich-curly__unified_cvo:demo .
docker run --rm --cpus=3 --gpus all osrr/umich-curly__unified_cvo:demo          # ends with [demo] RESULT: PASS

# paper setting, TUM RGB-D fr1/desk (344 MB); the sequence folder must be writable
wget https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_desk.tgz
tar xzf rgbd_dataset_freiburg1_desk.tgz -C <data>
docker run --rm --cpus=3 --gpus all -v <data>/rgbd_dataset_freiburg1_desk:/seq \
    osrr/umich-curly__unified_cvo:demo bash /cvo/docker/run_tum.sh /seq      # about 50 min
```

## Limitations / notes

- GPU required (CUDA 11.1 image, sm_52/61/75/86); no CPU-only path in the code. All runs used `--cpus=3` and a
  3-job build on an RTX 3090; CPU-only (`NVIDIA_VISIBLE_DEVICES=void`) aborts with `cudaErrorInsufficientDriver`.
- Result `partial`: the paper's headline semantic registration (Semantic CVO on KITTI stereo, Table I) was not run:
  it needs per-pixel semantic distributions from an external segmentation network and the KITTI odometry stereo
  set (not bundled). Only one of the nine TUM rows of Table II (fr1/desk, Color CVO) was reproduced; it matches
  (0.0372 vs 0.0384 m/s, 2.155 vs 2.142 deg/s). Geometric CVO on TUM was not run (no geometric RGB-D parameter
  file is marked as the paper's).
- RPE is my own implementation of the TUM `evaluate_rpe.py` definition (delta 1 s, all pairs, RMSE); the paper does
  not name its tool or delta, so small differences can come from that.
- The ground-truth check moves `source.pcd` by a known transform (same points, no noise): it validates the
  pipeline and pose conventions, not robustness. README example has no ground truth; the remaining 1.24 m mean NN
  distance reflects partial overlap of the two clouds (target has twice the points).
- Upstream tracked files are untouched: the Qt5/Ceres/OpenCV-4 issues are handled by `docker/compat.cmake`
  (`CMAKE_PROJECT_UnifiedCvo_INCLUDE`) and a header shim. Only 3 of ~30 executables are built.
- Image 9.2 GB (CUDA devel base 5.5 GB + PCL/VTK/Boost dev packages).

## Reviewer note (2026-12-16)

Partial confirmed. Color CVO frame-to-frame on full TUM fr1/desk gives RPE 0.0372 m/s and 2.155 deg/s, against paper Table II's 0.0384 m/s and 2.142 deg/s. This is a close match, but only 1 of 9 TUM rows was checked, and the RPE script is our re-implementation of the TUM definition. The headline semantic CVO on KITTI (Table I) was not run, because it needs semantic network outputs and KITTI stereo. The run used the GPU (RTX 3090), since the repo has no CPU path.
