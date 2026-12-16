# Unified CVO (ICRA 2021, "A New Framework for Registration of Semantic Point
# Clouds from Stereo and RGB-D Cameras") -- CUDA build + headless demo.
#
# Build (MAKE_JOBS limits parallel compilation):
#   docker build --build-arg MAKE_JOBS=3 -t unified_cvo:demo .
#
# Run the demo (needs an NVIDIA GPU and the NVIDIA container toolkit):
#   docker run --rm --gpus all unified_cvo:demo
# It runs the README example (color registration of demo_data/source.pcd and
# demo_data/target.pcd) plus a ground-truth check (source.pcd moved by a known
# rigid transform, recovered with geometric-only and with color CVO) and ends
# with "[demo] RESULT: PASS" or "[demo] RESULT: FAIL".
#
# Outputs (before_align.pcd / after_align.pcd ...) go to $CVO_OUT_DIR
# (default: a fresh temporary directory). To keep them:
#   docker run --rm --gpus all -v "$PWD/out:/out" -e CVO_OUT_DIR=/out unified_cvo:demo
#
# Paper setting (Table II): frame-to-frame Color CVO on TUM RGB-D fr1/desk
# (344 MB, https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_desk.tgz),
# RMSE of the relative pose error per second (about 3 s per frame pair):
#   docker run --rm --gpus all -v <data>/rgbd_dataset_freiburg1_desk:/seq \
#     unified_cvo:demo bash /cvo/docker/run_tum.sh /seq [MAX_FRAMES]
#
# Binaries are in /cvo/build/bin, e.g.
#   docker run --rm --gpus all unified_cvo:demo \
#     /cvo/build/bin/cvo_align_gpu_two_color_pcd demo_data/source.pcd demo_data/target.pcd cvo_params/cvo_outdoor_params.yaml
#
# Upstream recommends nvidia/cudagl:11.3 + Ubuntu 18.04 with gcc-9, Eigen,
# Sophus 1.0.0, Ceres, yaml-cpp 0.7 and PCL built from source. Ubuntu 20.04
# ships gcc-9, PCL 1.10, Ceres 1.14, yaml-cpp 0.6 and TBB 2020 (which still
# has tbb::task_scheduler_init, used by src/cvo/Cvo.cpp), so only Sophus is
# built from source here.

FROM nvidia/cuda:11.1.1-devel-ubuntu20.04

ARG MAKE_JOBS=3
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git wget ca-certificates pkg-config \
        libeigen3-dev libpcl-dev libopencv-dev libboost-all-dev \
        libsuitesparse-dev libtbb-dev libceres-dev libgoogle-glog-dev \
        libyaml-cpp-dev qtbase5-dev python3 python3-numpy python3-scipy \
    && rm -rf /var/lib/apt/lists/*

# Sophus 1.0.0 (header-only use; tests off)
RUN wget -q https://github.com/strasdat/Sophus/archive/refs/tags/v1.0.0.tar.gz -O /tmp/sophus.tgz \
    && tar -xzf /tmp/sophus.tgz -C /tmp \
    && cmake -S /tmp/Sophus-1.0.0 -B /tmp/Sophus-1.0.0/build -DBUILD_TESTS=OFF -DBUILD_EXAMPLES=OFF \
    && cmake --build /tmp/Sophus-1.0.0/build --target install -j"${MAKE_JOBS}" \
    && rm -rf /tmp/sophus.tgz /tmp/Sophus-1.0.0

# Sources first, docker/ helpers last, so editing the demo scripts does not
# trigger a rebuild of the CUDA library.
COPY CMakeLists.txt UnifiedCvoConfig.cmake.in /cvo/
COPY cmake /cvo/cmake
COPY include /cvo/include
COPY src /cvo/src
COPY thirdparty /cvo/thirdparty
COPY cvo_params /cvo/cvo_params
COPY demo_data /cvo/demo_data
COPY docker/compat.cmake /cvo/docker/compat.cmake
COPY docker/compat_include /cvo/docker/compat_include
WORKDIR /cvo

# Only the demo targets (and the libraries they need) are built; the full
# project has ~30 executables, many for datasets not bundled here.
RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
        -DUnifiedCvo_ENABLE_QT_VIEWER=OFF -DUnifiedCvo_ENABLE_ACVO=OFF \
        -DCMAKE_PROJECT_UnifiedCvo_INCLUDE=/cvo/docker/compat.cmake \
    && cmake --build build -j"${MAKE_JOBS}" --target \
        cvo_align_gpu_two_color_pcd cvo_align_gpu_two_pcd cvo_align_gpu_rgbd

COPY docker /cvo/docker
RUN useradd -m -u 1000 cvo
USER cvo

CMD ["bash", "/cvo/docker/run_demo.sh"]
